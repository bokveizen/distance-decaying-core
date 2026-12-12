# Figure 4 · Hyperparameter sensitivity

## Redraw the published summaries

From the repository root with the standard Python dependencies installed, run

```bash
python3 Q5_hyperparam/plot_figure4.py /tmp/figure4.pdf
```

The plot uses [figure4_summary.csv](figure4_summary.csv). Each row gives
the minimum, maximum, mean and standard deviation of runtime relative
to the default. The default has relative runtime 1 by definition.
The paper reports polynomial decay with exponent 1.

| Parameter | Decrease | Default | Increase |
| --- | ---: | ---: | ---: |
| Global filter radius (GF) | 1 | 2 | 3 |
| Local filter radius (LF) | 1 | 2 | 3 |
| Fallback threshold (FB) | 0.1% | 1% | 10% |

We recovered the summaries to three decimal places from the vector
drawing on page 9 of the [proceedings paper](../paper/camera-ready.pdf).
The original per-graph measurements and plotting script are unavailable.
This redraw preserves the statistics with a new layout. The plotted
upper and lower error-bar endpoints for FB at 10% are 2.338 and 1.070,
giving a mean of 1.704 and a standard deviation of 0.634.

To check the transcription, install PyMuPDF in a separate environment
and run the following commands. The extractor uses path positions and
tick marks specific to this PDF. It was tested with PyMuPDF 2.2.

```bash
python3 Q5_hyperparam/extract_figure4.py > /tmp/figure4.csv
diff -u Q5_hyperparam/figure4_summary.csv /tmp/figure4.csv
```

## Collect new measurements

After `make extract-data`, run a short example from the repository root.

```bash
OMP_NUM_THREADS=2 bash Q5_hyperparam/run_hyperparam.sh poly 1 web-polblogs web-google
python3 Q5_hyperparam/plot_figure4.py /tmp/new.pdf --logs Q5_hyperparam/log/poly_1 > /tmp/new.csv
```

Omit the graph names to benchmark all 23 graphs. This can take days.
The first two arguments select the decay family (poly or exp) and its
parameter. Each graph uses seven runs, one default and six changes to
a single parameter. Repeating a configuration replaces its logs and outputs.

The plotting command includes every graph directory under the specified
log path. Use a clean log directory for each experiment. Each timing
is divided by the default runtime on the same graph. We give graphs
equal weight and use the population standard deviation for new runs.
Every graph must have one complete, positive runtime for each setting.
Hardware and worker counts affect these measurements.
