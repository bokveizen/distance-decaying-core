# Third-Party Components

`src/KHCore.cpp` and `src/KHCore.h` are derived from the official KHCore implementation accompanying:

> Dai et al. "Scaling up Distance-Generalized Core Decomposition." CIKM 2021.

Upstream repository: <https://github.com/BITDataScience/khcore>
Upstream revision used for license verification: `79cd18abc448e33cd99a5625eb9193fdd78dc67a`

The upstream repository distributes KHCore under the GNU General Public
License version 2. These derived files therefore remain under GPL-2.0; the
license text is included at `LICENSES/GPL-2.0-only.txt`. They are retained to
reproduce the `(k,h)` baseline and preserve the attribution already present in
the experiment documentation. The root MIT license does not supersede their
GPL-2.0 terms.

The Makefile builds the modified KHCore sources as separate
`run_khcore` executables for the metric and dense-subgraph experiments.
The modified files record the dates of the changes. They reduce diagnostic
output and retain the original graph node IDs when reporting scores.
