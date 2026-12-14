# Dataset Archives

`data.tar.gz` contains the 23 standard graph edge lists used by Q1-Q3 and Q5. It extracts to `data/*.txt`.

`pokec_data.tar.gz` contains the full `soc-pokec` graph, the seed-42 snowball subgraphs, and their statistics. It extracts to `data/subgraphs_pokec/` and is managed by Git LFS.

From the repository root, extract both archives with:

```bash
make extract-data
```

## Sources and preprocessing

All 24 base graphs come from [Network Repository](https://networkrepository.com/). See [dataset attribution](ATTRIBUTION.md) for the download links, original notices, graph-specific references and Creative Commons Attribution-ShareAlike terms. Keep these credits with both archives.

The benchmark inputs are unweighted, undirected edge lists. We remove self-loops and duplicate edges and use the largest connected component for the standard benchmarks. The Pokec archive also contains eight seed-42 snowball traversal prefixes, from 10,000 to 1,280,000 nodes, and statistics for the full graph and each sample. See [the sampling workflow](../Q4_scalability/README.md).

## Matching the published inputs

We compared unordered edge sets against the linked downloads on 14 December 2026, ignoring loops and duplicates. The full Pokec graph and 22 of the 23 standard graphs matched. For web-google and web-BerkStan, use the linked ZIP files to reproduce the graph sizes in Table 1.

The published **ca-HepPh** input has 11,203 nodes and 117,618 edges. The linked source contains one additional edge, (1, 857), which is the only edge incident to node 1. Both graphs are connected. To reproduce the experiments, use the archived input or omit that edge and node 1 from the source graph. The cause of this difference is unknown.

[DATASETS.sha256](DATASETS.sha256) records the checksums of the uncompressed graph and statistics files. [ARTIFACTS.sha256](../ARTIFACTS.sha256) covers the archives. Run `make validate-archives` from the repository root to check them.
