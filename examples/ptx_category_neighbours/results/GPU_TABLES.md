# GPU run of the category neighbours

GTX 1660 SUPER, driver 591.74, torch 2.13.0+cu130, commit 742670c8c, Dec 26
2026 ([receipt](https://github.com/s243a/UnifyWeaver/pull/4639#issuecomment-8103528613)).
Written by `run.py report` from [check_pc.jsonl](check_pc.jsonl) and
[gpu.jsonl](gpu.jsonl). The first table is the same PC's CPU.
"Kernel" is the op's launch wrapper on prepared inputs, by CUDA events, with
its output buffers allocated inside.

| data | links | predicate | IR ops | PTX instructions | lower s | wrong: SWI / oracle / simulator | SWI ms per 1,000 rows |
|---|---|---|---:|---:|---:|---|---:|
| wide_enwiki | real | `closest/3` | 349 | 2366 | 1.82 | 0 of 14,368 / 0 of 37 / 0 of 37 | 1.9 |
| wide_enwiki | real | `closest_agg/3` | 550 | 3894 | 1.94 | 0 of 14,368 / 0 of 37 / 0 of 37 | 2.2 |
| wide_enwiki | real | `related/3` | 487 | 3410 | 1.87 | 0 of 14,368 / 0 of 75 / 0 of 75 | 2.6 |
| wide_enwiki | real | `related_facts/3` | 1426 | 11316 | 2.87 | 0 of 14,368 / 0 of 75 / 0 of 75 | 1.5 |
| wide_enwiki | real | `near/4` | 891 | 6251 | 3.16 | 0 of 14,368 / 0 of 37 / 0 of 37 | 3.6 |
| wide_enwiki | real | `near_join/4` | 12179 | 84676 | 4.52 | 0 of 14,368 / 0 of 37 / 0 of 23 | 6.6 |
| wide_enwiki | real | `near3/8` | 15689 | 99318 | 6.22 | 0 of 14,368 / 0 of 37 / 0 of 20 | 15.0 |

Median kernel / end-to-end ms by batch size:

| data | links | predicate | IR ops | JIT level | JIT s | wrong: op / raw | 1,024 | 16,384 | 262,144 |
|---|---|---|---:|---|---:|---|---|---|---|
| wide_enwiki | real | `closest/3` | 349 | default | 0.223 | 0 / 0 of 14,404 | 0.059 / 1.188 | 0.075 / 1.031 | 0.293 / 2.352 |
| wide_enwiki | real | `closest_agg/3` | 550 | default | 0.062 | 0 / 0 of 14,404 | 0.074 / 1.228 | 0.133 / 1.040 | 1.565 / 3.800 |
| wide_enwiki | real | `related/3` | 487 | default | 0.184 | 0 / 0 of 14,443 | 0.056 / 1.020 | 0.080 / 1.088 | 0.446 / 2.538 |
| wide_enwiki | real | `related_facts/3` | 1426 | default | 0.257 | 0 / 0 of 14,443 | 0.082 / 1.020 | 0.143 / 1.096 | 1.397 / 3.559 |
| wide_enwiki | real | `near/4` | 891 | default | 0.385 | 0 / 0 of 14,404 | 0.075 / 1.114 | 0.166 / 1.208 | 2.702 / 5.259 |
| wide_enwiki | real | `near_join/4` | 12179 | 1 | 24.877 | 0 / 0 of 14,404 | 0.703 / 1.650 | 2.524 / 3.914 | 39.110 / 42.722 |
| wide_enwiki | real | `near3/8` | 15689 | 1 | 7.283 | 0 / 0 of 14,404 | 2.716 / 4.473 | 1.795 / 2.858 | 24.462 / 28.718 |
| wide_enwiki | shuffled | `closest/3` | 349 | default | 0.304 | 0 / 0 of 14,405 | 0.059 / 0.975 | 0.079 / 1.044 | 0.325 / 2.332 |
| wide_enwiki | shuffled | `closest_agg/3` | 550 | default | 0.065 | 0 / 0 of 14,405 | 0.063 / 0.967 | 0.134 / 1.053 | 1.550 / 3.626 |
| wide_enwiki | shuffled | `related/3` | 487 | default | 0.236 | 0 / 0 of 14,443 | 0.060 / 1.100 | 0.084 / 1.206 | 0.444 / 2.722 |
| wide_enwiki | shuffled | `related_facts/3` | 1426 | default | 0.334 | 0 / 0 of 14,443 | 0.085 / 1.092 | 0.148 / 1.233 | 1.386 / 3.802 |
| wide_enwiki | shuffled | `near/4` | 891 | default | 0.281 | 0 / 0 of 14,405 | 0.079 / 1.028 | 0.198 / 1.112 | 3.320 / 5.813 |
| wide_enwiki | shuffled | `near_join/4` | 12179 | 1 | 24.889 | 0 / 0 of 14,405 | 0.699 / 1.607 | 2.530 / 3.491 | 39.204 / 42.888 |
| wide_enwiki | shuffled | `near3/8` | 15689 | 1 | 6.25 | 0 / 0 of 14,405 | 2.679 / 3.978 | 1.796 / 2.800 | 24.395 / 28.472 |
| wide_enwiki | even | `closest/3` | 349 | default | 0.148 | 0 / 0 of 14,399 | 0.057 / 0.949 | 0.072 / 1.017 | 0.250 / 2.141 |
| wide_enwiki | even | `closest_agg/3` | 550 | default | 0.062 | 0 / 0 of 14,399 | 0.061 / 0.953 | 0.132 / 1.033 | 1.598 / 3.502 |
| wide_enwiki | even | `related/3` | 487 | default | 0.157 | 0 / 0 of 14,443 | 0.056 / 1.032 | 0.082 / 1.113 | 0.445 / 2.556 |
| wide_enwiki | even | `related_facts/3` | 1426 | default | 0.248 | 0 / 0 of 14,443 | 0.081 / 1.043 | 0.145 / 1.133 | 1.266 / 3.404 |
| wide_enwiki | even | `near/4` | 891 | default | 0.288 | 0 / 0 of 14,399 | 0.070 / 1.046 | 0.171 / 1.083 | 3.026 / 5.538 |
| wide_enwiki | even | `near_join/4` | 12179 | 1 | 24.213 | 0 / 0 of 14,399 | 0.692 / 1.615 | 2.486 / 3.450 | 38.891 / 42.477 |
| wide_enwiki | even | `near3/8` | 15689 | 1 | 6.488 | 0 / 0 of 14,399 | 2.690 / 3.975 | 1.742 / 2.869 | 23.714 / 27.654 |
| wide_simplewiki | real | `closest/3` | 1015 | default | 0.508 | 0 / 0 of 10,433 | 0.080 / 0.949 | 0.195 / 1.089 | 1.683 / 3.769 |
| wide_simplewiki | real | `closest_agg/3` | 1630 | default | 0.205 | 0 / 0 of 10,433 | 0.094 / 0.953 | 0.440 / 1.350 | 12.845 / 15.542 |
| wide_simplewiki | real | `related/3` | 3367 | 1 | 0.801 | 0 / 0 of 10,471 | 0.143 / 1.065 | 0.474 / 1.444 | 6.229 / 8.753 |
| wide_simplewiki | real | `near/4` | 1647 | default | 0.542 | 0 / 0 of 10,433 | 0.098 / 0.981 | 0.238 / 1.167 | 2.917 / 5.132 |
