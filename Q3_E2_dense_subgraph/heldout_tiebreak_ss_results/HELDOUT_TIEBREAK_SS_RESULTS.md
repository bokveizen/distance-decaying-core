# Held-out tie-break DSD with validation-based semi-supervised tuning

Metrics are computed on train edges, `(k,h)` and `(k,f)` configurations are selected on validation-edge density, and final quality is reported on held-out test-edge density.

## Protocol

- Datasets: soc-wiki-Vote, web-BerkStan, web-edu, web-google, web-indochina-2004, web-polblogs, web-spam, web-webbase-2001
- Split: 0.70/0.10/0.20
- Seeds: 0, 1, 2, 3, 4
- Budgets: 5%, 10%, 20%

## Main non-oracle results

| method | mean normalized test score |
|---|---:|
| default | 1.0000 |
| degree | 0.9819 |
| trussness | 0.9706 |
| cliqueness | 0.9714 |
| random_mean | 1.0001 |
| khcore_ss | 1.0150 |
| fcore_ss | 1.0282 |

## Oracle diagnostics

| method | mean normalized test score |
|---|---:|
| khcore_oracle | 1.0277 |
| fcore_oracle | 1.0362 |

## Paired margins

| comparison | mean margin | wins | ties | losses | bootstrap 95% CI |
|---|---:|---:|---:|---:|---|
| fcore_ss_minus_default | 0.0282 | 59 | 27 | 34 | [0.0164, 0.0425] |
| fcore_ss_minus_degree | 0.0463 | 82 | 15 | 23 | [0.0318, 0.0625] |
| fcore_ss_minus_trussness | 0.0576 | 86 | 9 | 25 | [0.0383, 0.0791] |
| fcore_ss_minus_cliqueness | 0.0568 | 84 | 11 | 25 | [0.0376, 0.0783] |
| fcore_ss_minus_random_mean | 0.0281 | 74 | 5 | 41 | [0.0171, 0.0397] |
| fcore_ss_minus_khcore_ss | 0.0131 | 46 | 43 | 31 | [0.0057, 0.0215] |
