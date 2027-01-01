# GPU run of the category neighbours, split and unsplit

GTX 1660 SUPER, driver 591.74, torch 2.13.0+cu130, commit e24ad81b4, Jan 1 2027,
one run. Written by `run.py report` from
[split_simplewiki.jsonl](split_simplewiki.jsonl) and
[split_enwiki.jsonl](split_enwiki.jsonl), as they came from the PC: 27 records,
three processes for each of nine kernels, none refused or failed. Every step
ended with exit code 0, and the checkout was clean at that commit before and
after. SHA-256:

```
2e2d3dbd61e8569af4bc300ad6ac433d048f0f5246dcc0153c9d9c8dd00b591c  split_simplewiki.jsonl
3e34629fa4d7621044be58b52986bb90e4ffe0aa2bb71e7d5fd11a908e4fa813  split_enwiki.jsonl
```

Before the timing, the kernel's status was checked on every row of the batch,
its values on the rows that have an answer, and everything that the op returns
on every row. "Predicted before" is from [gpu.jsonl](gpu.jsonl).

Median kernel / end-to-end ms by batch size:

| data | links | predicate | IR ops | JIT level | JIT s | wrong: op / raw | 16,384 | 262,144 |
|---|---|---|---:|---|---:|---|---|---|
| wide_simplewiki | real | `closest/3` | 1015 | default | 0.486 | 0 / 0 of 10,433 | 0.193 / 1.125 | 1.466 / 3.464 |
| wide_simplewiki | real | `closest_agg/3` | 1630 | default | 0.187 | 0 / 0 of 10,433 | 0.447 / 1.407 | 13.105 / 16.037 |
| wide_simplewiki | real | `related/3` | 3367 | 1 | 0.873 | 0 / 0 of 10,471 | 0.471 / 1.507 | 6.229 / 8.914 |
| wide_simplewiki | real | `near/4` | 1647 | default | 0.577 | 0 / 0 of 10,433 | 0.239 / 1.174 | 2.567 / 4.865 |
| wide_simplewiki | real | `closest/3` | 1015 | default | 0.42 | 0 / 0 of 10,433 | 0.190 / 1.098 | 1.464 / 3.449 |
| wide_simplewiki | real | `closest_agg/3` | 1630 | default | 0.192 | 0 / 0 of 10,433 | 0.442 / 1.353 | 12.996 / 15.770 |
| wide_simplewiki | real | `related/3` | 3367 | 1 | 0.874 | 0 / 0 of 10,471 | 0.473 / 1.512 | 6.218 / 8.967 |
| wide_simplewiki | real | `near/4` | 1647 | default | 0.587 | 0 / 0 of 10,433 | 0.238 / 1.167 | 2.590 / 5.088 |
| wide_simplewiki | real | `closest/3` | 1015 | default | 0.414 | 0 / 0 of 10,433 | 0.190 / 1.119 | 1.474 / 3.921 |
| wide_simplewiki | real | `closest_agg/3` | 1630 | default | 0.19 | 0 / 0 of 10,433 | 0.462 / 1.394 | 13.581 / 16.432 |
| wide_simplewiki | real | `related/3` | 3367 | 1 | 0.934 | 0 / 0 of 10,471 | 0.469 / 1.512 | 6.746 / 9.354 |
| wide_simplewiki | real | `near/4` | 1647 | default | 0.568 | 0 / 0 of 10,433 | 0.240 / 1.198 | 2.611 / 5.378 |
| wide_enwiki | real | `closest/3` | 349 | default | 0.147 | 0 / 0 of 14,404 | 0.078 / 1.068 | 0.246 / 2.157 |
| wide_enwiki | real | `closest_agg/3` | 550 | default | 0.062 | 0 / 0 of 14,404 | 0.136 / 1.069 | 1.536 / 3.487 |
| wide_enwiki | real | `related/3` | 487 | default | 0.169 | 0 / 0 of 14,443 | 0.085 / 1.152 | 0.367 / 2.515 |
| wide_enwiki | real | `related_facts/3` | 1426 | default | 0.254 | 0 / 0 of 14,443 | 0.146 / 1.166 | 1.149 / 3.317 |
| wide_enwiki | real | `near/4` | 891 | default | 0.247 | 0 / 0 of 14,404 | 0.173 / 1.125 | 2.759 / 5.798 |
| wide_enwiki | real | `closest/3` | 349 | default | 0.131 | 0 / 0 of 14,404 | 0.078 / 1.083 | 0.246 / 2.257 |
| wide_enwiki | real | `closest_agg/3` | 550 | default | 0.059 | 0 / 0 of 14,404 | 0.136 / 1.102 | 1.496 / 3.654 |
| wide_enwiki | real | `related/3` | 487 | default | 0.148 | 0 / 0 of 14,443 | 0.084 / 1.129 | 0.366 / 2.465 |
| wide_enwiki | real | `related_facts/3` | 1426 | default | 0.241 | 0 / 0 of 14,443 | 0.145 / 1.170 | 1.138 / 3.301 |
| wide_enwiki | real | `near/4` | 891 | default | 0.249 | 0 / 0 of 14,404 | 0.172 / 1.107 | 2.698 / 4.977 |
| wide_enwiki | real | `closest/3` | 349 | default | 0.134 | 0 / 0 of 14,404 | 0.077 / 1.056 | 0.246 / 2.150 |
| wide_enwiki | real | `closest_agg/3` | 550 | default | 0.059 | 0 / 0 of 14,404 | 0.134 / 1.061 | 1.515 / 3.452 |
| wide_enwiki | real | `related/3` | 487 | default | 0.157 | 0 / 0 of 14,443 | 0.084 / 1.118 | 0.366 / 2.470 |
| wide_enwiki | real | `related_facts/3` | 1426 | default | 0.245 | 0 / 0 of 14,443 | 0.145 / 1.125 | 1.145 / 3.308 |
| wide_enwiki | real | `near/4` | 891 | default | 0.245 | 0 / 0 of 14,404 | 0.176 / 1.118 | 2.706 / 4.925 |

One launch / the same rows split, by median time in each process. Above 1 the split is faster.

| data | links | predicate | rows per launch | verdict | kernel | op | end to end | kernel ms: one, split | predicted before | estimate in this run |
|---|---|---|---:|---|---|---|---|---|---:|---:|
| wide_simplewiki | real | `closest/3` | 16,384 | costs time | 0.76, 0.77, 0.75 | 0.86, 0.87, 0.86 | 0.92, 0.92, 0.93 | 1.47, 1.92 | 0.54 | 0.48 |
| wide_simplewiki | real | `closest/3` | 32,768 (secondary) | costs time | 0.86, 0.85, 0.86 | 0.93, 0.93, 0.97 | 0.98, 0.97, 1.00 | 1.47, 1.71 | - | - |
| wide_simplewiki | real | `closest_agg/3` | 16,384 | helps | 2.19, 2.18, 2.27 | 2.12, 2.15, 2.16 | 2.00, 1.99, 1.95 | 13.10, 5.99 | 1.82 | 1.84 |
| wide_simplewiki | real | `closest_agg/3` | 32,768 (secondary) | helps | 1.66, 1.68, 1.70 | 1.65, 1.71, 1.63 | 1.60, 1.59, 1.55 | 13.10, 7.90 | - | - |
| wide_simplewiki | real | `related/3` | 16,384 | undecided | 0.97, 0.97, 1.06 | 0.98, 0.98, 0.89 | 1.01, 1.01, 0.96 | 6.23, 6.42 | 0.82 | 0.83 |
| wide_simplewiki | real | `related/3` | 32,768 (secondary) | undecided | 0.98, 0.98, 0.98 | 0.99, 1.00, 1.00 | 1.01, 1.02, 0.98 | 6.23, 6.35 | - | - |
| wide_simplewiki | real | `near/4` | 16,384 | undecided | 0.98, 0.85, 0.95 | 1.04, 1.01, 1.03 | 1.02, 1.07, 1.04 | 2.59, 2.76 | 0.77 | 0.68 |
| wide_simplewiki | real | `near/4` | 32,768 (secondary) | undecided | 0.99, 0.98, 0.99 | 1.05, 1.04, 1.03 | 1.05, 1.05, 1.05 | 2.59, 2.65 | - | - |
| wide_enwiki | real | `closest/3` | 16,384 | costs time | 0.27, 0.27, 0.26 | 0.51, 0.52, 0.52 | 0.75, 0.75, 0.76 | 0.25, 0.93 | 0.24 | 0.20 |
| wide_enwiki | real | `closest/3` | 32,768 (secondary) | costs time | 0.50, 0.51, 0.51 | 0.74, 0.75, 0.75 | 0.88, 0.88, 0.90 | 0.25, 0.49 | - | - |
| wide_enwiki | real | `closest_agg/3` | 16,384 | helps | 1.14, 1.11, 1.12 | 1.22, 1.18, 1.16 | 1.10, 1.11, 1.11 | 1.51, 1.35 | 0.73 | 0.71 |
| wide_enwiki | real | `closest_agg/3` | 32,768 (secondary) | helps | 1.16, 1.15, 1.12 | 1.24, 1.22, 1.18 | 1.13, 1.16, 1.12 | 1.51, 1.33 | - | - |
| wide_enwiki | real | `related/3` | 16,384 | costs time | 0.39, 0.39, 0.39 | 0.60, 0.62, 0.61 | 0.80, 0.80, 0.79 | 0.37, 0.94 | 0.35 | 0.27 |
| wide_enwiki | real | `related/3` | 32,768 (secondary) | costs time | 0.71, 0.70, 0.71 | 0.85, 0.86, 0.84 | 0.94, 0.95, 0.94 | 0.37, 0.52 | - | - |
| wide_enwiki | real | `related_facts/3` | 16,384 | costs time | 0.82, 0.82, 0.82 | 0.92, 0.92, 0.93 | 0.96, 0.97, 0.95 | 1.14, 1.40 | 0.61 | 0.49 |
| wide_enwiki | real | `related_facts/3` | 32,768 (secondary) | undecided | 1.00, 1.00, 1.00 | 1.07, 1.06, 1.06 | 1.04, 1.04, 1.03 | 1.14, 1.14 | - | - |
| wide_enwiki | real | `near/4` | 16,384 | helps | 1.37, 1.35, 1.38 | 1.38, 1.37, 1.38 | 1.26, 1.23, 1.22 | 2.71, 1.99 | 1.02 | 0.98 |
| wide_enwiki | real | `near/4` | 32,768 (secondary) | helps | 1.17, 1.14, 1.15 | 1.19, 1.18, 1.19 | 1.17, 1.13, 1.13 | 2.71, 2.36 | - | - |
