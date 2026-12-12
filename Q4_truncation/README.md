# Bounded-hop decomposition (Table 9 and Appendix H.4)

From the repository root run:

    make truncation
    OMP_NUM_THREADS=2 build/truncated tests/data/toy_graph.txt /tmp/cores.txt poly 10 2
    make smoke-truncation

Arguments are graph, output, family (poly or exp), decay parameter, and integer
radius H. H=0 requests full range. A positive H sets contributions beyond H
to zero. The result is exact for this truncated function. The solver rebuilds
affected scores by bounded BFS after each batch. Inputs are integer edge
pairs, outputs are node/score pairs. A self-loop can declare an isolated node.

For the Delicious experiment run after make extract-data:

    build/truncated data/soc-delicious.txt /tmp/dlcs.txt poly 10 2

The algorithm timer covers initialization and peeling. Compare scores by
matching node IDs and computing Spearman correlation with full-range scores.
The small and medium CSVs contain radius experiments (missing runs are
unavailable). scale.csv records rounded Table 39 measurements. Blank correlations
mean a matching full-range reference was unavailable. Table 9 compares distinct
historical runs on Delicious. Full-range exact took 123.8 h and 1% sampling
took 15.3 h (rho .662). Both correlations used a separate 70.7 h exact
reference. Hardware and timing variation make these descriptive results.
