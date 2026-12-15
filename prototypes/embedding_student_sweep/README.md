# Top-k mixing layer: first sweep

A first experiment for the layer proposed in
[`EMBEDDING_STUDENT_PREDICATES_PROPOSAL.md`](../../docs/proposals/EMBEDDING_STUDENT_PREDICATES_PROPOSAL.md)
("A top-k attention layer with its own keys and values"). Prototype
code, CPU only. Nothing in `src/` uses it.

## Result

Three seeds per row; the figure is the mean, with the range in
brackets. Held-out and test are each 10% of the items, never trained
on. "Best epoch" is the epoch with the lowest held-out KL, and every
other column is measured at that epoch.

| Heads | Key penalty | Held-out KL | Test KL | Held-out top-1 | Held-out hops of pick | Key pairs > 0.9, start → end | Best epoch | Train time, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none (frozen baseline) | – | 2.217 (2.217–2.217) | 2.239 (2.239–2.239) | 0.331 (0.331–0.331) | 3.68 (3.68–3.68) | – | 62 (55–66) | 110 (105–115) |
| 64 | margin, weight 1 | 1.480 (1.477–1.484) | 1.496 (1.487–1.502) | 0.334 (0.331–0.338) | 2.86 (2.84–2.90) | 0 (0–0) → 0 (0–0) of 2016 | 93 (80–100) | 164 (148–183) |
| 64 | off | 1.480 (1.474–1.483) | 1.498 (1.493–1.501) | 0.336 (0.333–0.340) | 2.84 (2.79–2.87) | 0 (0–0) → 0 (0–0) of 2016 | 92 (82–100) | 140 (136–145) |
| 256 | margin, weight 1 | 1.387 (1.381–1.392) | 1.427 (1.414–1.440) | 0.323 (0.318–0.327) | 2.91 (2.90–2.91) | 5 (4–5) → 0 (0–0) of 32640 | 48 (40–53) | 158 (154–162) |
| 256 | off | 1.388 (1.386–1.390) | 1.426 (1.413–1.438) | 0.323 (0.319–0.326) | 2.89 (2.88–2.91) | 5 (4–5) → 0 (0–0) of 32640 | 47 (39–51) | 158 (156–160) |
| **1024** | margin, weight 1 | **1.346** (1.340–1.350) | 1.386 (1.374–1.397) | 0.297 (0.291–0.301) | 2.95 (2.92–2.99) | 7 (5–10) → 0 (0–0) of 523776 | 49 (35–59) | 159 (152–169) |
| 1024 | off | 1.342 (1.331–1.351) | 1.381 (1.369–1.394) | 0.306 (0.297–0.312) | 2.91 (2.88–2.95) | 7 (5–10) → 0 (0–0) of 523776 | 52 (48–59) | 158 (157–161) |

Training time is 100 epochs on 4 CPU cores, with other runs sharing the
machine. The raw rows, including the held-out KL after every epoch, are
in [`results_sweep.json`](results_sweep.json).

What the table shows:

- **Held-out KL picks 1,024 heads**, and the test split agrees. Against
  the frozen baseline the KL falls from 2.22 to 1.35.
- **Most of the gain comes from the first 64 heads.** 64 heads reach
  1.48. Going to 256 gains another 0.09 and to 1,024 another 0.04.
- **Top-1 accuracy does not improve.** It stays at 0.33 for 64 heads
  and falls to about 0.30 at 1,024. What improves is how far the pick
  is from the true folder: 3.7 hops for the baseline, about 2.9 with
  the layer. This is the behaviour the model spec warns about under
  "Two objectives that are easy to confuse": matching a
  distance-softened teacher rewards spreading mass over nearby folders.
- **The key penalty made no measurable difference.** With it off, the
  results are within the spread between seeds. At most 10 of 523,776
  key pairs start above a cosine of 0.9, and none remain at the best
  epoch whether the penalty is on or off. On this data the keys do not
  collapse, so the penalty was not put under stress.
- **The larger layers overfit.** At 256 and 1,024 heads the best
  held-out KL comes at about epoch 50, and by epoch 100 it is 0.01 to
  0.03 worse.
- **The frozen vector ends up a small part of the mix.** The learned
  mixing weight ends between 7 and 16. The frozen query vector has
  length one, so the attended value dominates the direction of the
  result. The layer behaves mostly as a routed lookup of learned
  vectors, less as a correction to the frozen embedding.

## Second sweep: heads mixed per item (k)

**Chosen starting configuration: 64 heads, k = 12.** It was chosen by
John after the k = 8 and k = 16 rows below, as the midpoint between
them, and then measured.

Same data, split, seeds, objective and optimizer as the first sweep,
with the key penalty on. The baseline and the k = 4 row are the first
sweep's runs. Raw rows are in
[`results_k_sweep.json`](results_k_sweep.json).

| Heads | k | Held-out KL | Test KL | Held-out top-1 | Held-out hops of pick | Best epoch |
| --- | --- | --- | --- | --- | --- | --- |
| none (frozen baseline) | – | 2.217 (2.217–2.217) | 2.239 (2.239–2.239) | 0.331 (0.331–0.331) | 3.68 (3.68–3.68) | 62 (55–66) |
| 64 | 1 | 1.689 (1.670–1.700) | 1.713 (1.707–1.722) | 0.362 (0.360–0.363) | 3.26 (3.23–3.28) | 99 (97–100) |
| 64 | 2 | 1.521 (1.515–1.529) | 1.545 (1.537–1.552) | 0.340 (0.336–0.344) | 2.95 (2.90–3.00) | 79 (61–98) |
| 64 | 4 | 1.480 (1.477–1.484) | 1.496 (1.487–1.502) | 0.334 (0.331–0.338) | 2.86 (2.84–2.90) | 93 (80–100) |
| 64 | 8 | 1.467 (1.464–1.469) | 1.474 (1.467–1.483) | 0.333 (0.332–0.335) | 2.81 (2.77–2.84) | 99 (97–100) |
| **64** | **12** | 1.469 (1.463–1.474) | 1.475 (1.472–1.479) | 0.334 (0.333–0.336) | 2.79 (2.78–2.80) | 95 (92–99) |
| 64 | 16 | 1.469 (1.466–1.474) | 1.470 (1.467–1.473) | 0.333 (0.328–0.339) | 2.78 (2.72–2.83) | 100 (99–100) |
| 32 | 8 | 1.541 (1.534–1.545) | 1.547 (1.545–1.550) | 0.343 (0.341–0.345) | 2.83 (2.81–2.86) | 99 (99–100) |
| 128 | 8 | 1.405 (1.401–1.409) | 1.428 (1.425–1.435) | 0.320 (0.312–0.330) | 2.79 (2.72–2.83) | 95 (92–97) |

What the table shows:

- **At 64 heads, k = 8, 12 and 16 cannot be told apart.** Their
  held-out KL is 1.467 to 1.469 and the ranges over seeds overlap. By
  the stated rule (lowest mean held-out KL) the pick is k = 8, by 0.002.
  The measured k = 12 row is level with both, so the chosen default
  costs nothing on any column.
- **KL improves with k up to 8 and then stops.** k = 1 gives 1.69,
  k = 4 gives 1.48, k = 8 gives 1.47.
- **Top-1 points the other way.** k = 1 has the best top-1, 0.362, and
  is the only setting clearly above the frozen baseline's 0.331. It
  also has the worst KL and the furthest picks.
- **Hops improve with k**, from 3.26 at k = 1 to about 2.8 from k = 8
  on.
- **Head count at k = 8 shows the same trade.** 128 heads has the
  lowest KL (1.405) and the lowest top-1 (0.320). 32 heads has the
  highest KL (1.541) and the highest top-1 of the three (0.343). Hops
  are about the same for all three.
- **So held-out KL and top-1 disagree on both axes.** More heads, and
  more heads mixed per item, give a smoother predicted distribution and
  nearer misses. Fewer give more exact hits. KL alone would pick 128
  heads; 64 was kept as the middle of that trade.
- **Several rows had not finished improving.** Where the best epoch is
  95 to 100 the run was still improving when it stopped, so those
  figures are slightly pessimistic. That applies to k = 1, 8, 12 and
  16 at 64 heads and to 32 heads.
- **No key pair is above a cosine of 0.9** at the start or the end of
  any 32- or 64-head run. At 128 heads one pair starts above it and
  none ends above it.
- **The mixing weight grows with k**, from about 3 at k = 1 to 19 at
  k = 16.

Training times are not reported for this sweep: two or three runs
shared the four cores.

## Recall by list size (reliability)

The question here is how long a shortlist must be for the true folder
to be on it, for a system that hands the shortlist to an LLM. The
numbers are for the nine settings of the k sweep, on the 2,129 test
items.

**Three measurements that are not the same thing:**

- **Soft-teacher KL** compares the student's whole distribution with
  the teacher's, which puts mass on folders near the true one.
- **True-folder probability**, `−ln q(true)`, looks only at the mass
  on the true folder.
- **True-folder rank** looks only at how many folders score higher.
  Recall at N is the share of items with rank at most N.

A model can improve one and not the others. If the true folder stays
10th while its probability falls from 2% to 0.2%, hit@10 is unchanged.

**Two kinds of spread, kept apart.** Square brackets are 95% intervals
from resampling the test items 1,000 times, for the mean over three
seeds. One resample uses the same items for every row and list size,
so list sizes are not treated as independent observations. Ranges over
seeds are in [`results_recall.json`](results_recall.json).

**How these were obtained.** The first two sweeps saved no trained
parameters, so all 27 runs were trained again with the same seeds and
the best-epoch parameters saved. The reruns reproduce the earlier
held-out and test KL exactly, with the same best epoch in every run.
Ties in score are ranked by folder index, as the top-1 pick ranks
them, so hit@1 equals top-1.

### Reliability and first page

"Reliable 90%" is the smallest list size whose lower 95% bound on
recall is at least 90%. It is the number to choose a setting by. The
first page is the smallest list size with recall of at least 50%,
which is the median rank of the true folder.

| Heads | k | List size for reliable 90% | List size where recall reaches 90% | First page: list size for 50% |
| --- | --- | --- | --- | --- |
| none (frozen baseline) | – | 176 | 146 [121, 176] | 3 [3, 3] |
| 64 | 1 | 114 | 94 [77, 114] | 3 [2, 3] |
| 64 | 2 | 122 | 101 [84, 122] | 3 [3, 3] |
| 64 | 4 | 114 | 99 [83, 114] | 3 [3, 3] |
| 64 | 8 | 117 | 99 [81, 117] | 3 [3, 3] |
| 64 | 12 | 128 | 106 [86, 128] | 3 [3, 3] |
| 64 | 16 | 122 | 102 [82, 122] | 3 [3, 3] |
| 32 | 8 | 118 | 97 [80, 118] | 3 [3, 3] |
| 128 | 8 | 128 | 111 [91, 128] | 3 [3, 4] |

- **Every setting with the layer needs 114 to 128 folders** for
  reliable 90%. The frozen baseline needs 176.
- **The first page is 3 folders for every setting.** It does not
  separate them.
- **These list sizes should not be compared with each other
  directly.** Near 90% the curve is flat, so a small change in hit rate
  moves the list size by several places. Use the paired differences
  below.

### Paired differences at a fixed list size

Both settings are scored on the same resampled items, and the interval
is on the difference itself. Points of hit rate, row minus column;
bold means the 95% interval excludes zero.

At 120 folders:

| | base | 64/k1 | 64/k2 | 64/k4 | 64/k8 | 64/k12 | 64/k16 | 32/k8 | 128/k8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | – | **-2.7** | **-2.4** | **-2.8** | **-2.6** | **-2.1** | **-2.4** | **-2.6** | **-1.9** |
| 64/k1 | **+2.7** | – | +0.3 | -0.1 | +0.1 | +0.6 | +0.3 | +0.1 | +0.8 |
| 64/k2 | **+2.4** | -0.3 | – | -0.4 | -0.3 | +0.3 | -0.0 | -0.2 | +0.5 |
| 64/k4 | **+2.8** | +0.1 | +0.4 | – | +0.1 | **+0.7** | +0.4 | +0.2 | **+0.9** |
| 64/k8 | **+2.6** | -0.1 | +0.3 | -0.1 | – | **+0.5** | +0.2 | +0.1 | **+0.8** |
| 64/k12 | **+2.1** | -0.6 | -0.3 | **-0.7** | **-0.5** | – | -0.3 | -0.5 | +0.2 |
| 64/k16 | **+2.4** | -0.3 | +0.0 | -0.4 | -0.2 | +0.3 | – | -0.2 | +0.5 |
| 32/k8 | **+2.6** | -0.1 | +0.2 | -0.2 | -0.1 | +0.5 | +0.2 | – | +0.7 |
| 128/k8 | **+1.9** | -0.8 | -0.5 | **-0.9** | **-0.8** | -0.2 | -0.5 | -0.7 | – |

At 50 folders:

| | base | 64/k1 | 64/k2 | 64/k4 | 64/k8 | 64/k12 | 64/k16 | 32/k8 | 128/k8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | – | **-2.5** | **-1.6** | **-2.0** | **-2.1** | **-2.1** | **-2.0** | **-2.5** | -0.9 |
| 64/k1 | **+2.5** | – | +0.9 | +0.5 | +0.4 | +0.4 | +0.5 | +0.1 | **+1.6** |
| 64/k2 | **+1.6** | -0.9 | – | -0.4 | -0.5 | -0.5 | -0.4 | **-0.9** | +0.7 |
| 64/k4 | **+2.0** | -0.5 | +0.4 | – | -0.1 | -0.1 | -0.0 | -0.5 | **+1.1** |
| 64/k8 | **+2.1** | -0.4 | +0.5 | +0.1 | – | +0.0 | +0.1 | -0.4 | **+1.2** |
| 64/k12 | **+2.1** | -0.4 | +0.5 | +0.1 | -0.0 | – | +0.1 | -0.4 | **+1.2** |
| 64/k16 | **+2.0** | -0.5 | +0.4 | +0.0 | -0.1 | -0.1 | – | -0.4 | **+1.1** |
| 32/k8 | **+2.5** | -0.1 | **+0.9** | +0.5 | +0.4 | +0.4 | +0.4 | – | **+1.6** |
| 128/k8 | +0.9 | **-1.6** | -0.7 | **-1.1** | **-1.2** | **-1.2** | **-1.1** | **-1.6** | – |

- **The layer beats the frozen baseline at 120 folders in every
  setting**, by 1.9 to 2.8 points, each with an interval that excludes
  zero. At 50 folders the same holds except for 128 heads.
- **Among the 64-head settings almost nothing is separated.** The
  largest difference at 120 folders is 0.7 points.
- **64 heads at k = 1 against k = 2 is not a real difference:** +0.3
  points at 120 folders and +0.9 at 50, both intervals including zero.
- **The chosen default, 64 heads with k = 12, is slightly behind k = 4
  and k = 8 at 120 folders**, by 0.7 [0.1, 1.3] and 0.5 [0.1, 1.0]
  points. At 50 folders it is level with both.
- **128 heads is the weakest of the layer settings for recall**, by
  about 1 to 1.6 points at 50 folders, although it has the best KL.

### Points on the curve

Percent of test items with the true folder in the top N.

| Heads | k | hit@1 | hit@5 | hit@10 | hit@25 | hit@50 | hit@100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none (frozen baseline) | – | 34.3 [32.4, 36.4] | 60.6 [58.6, 62.8] | 69.6 [67.7, 71.5] | 78.1 [76.4, 79.8] | 83.4 [81.9, 85.0] | 87.5 [86.1, 88.8] |
| 64 | 1 | 36.5 [34.7, 38.5] | 61.9 [60.1, 63.8] | 71.3 [69.5, 73.1] | 79.8 [78.1, 81.4] | 85.9 [84.5, 87.3] | 90.3 [89.1, 91.4] |
| 64 | 2 | 34.9 [33.1, 36.7] | 61.2 [59.3, 63.1] | 70.2 [68.3, 71.9] | 79.4 [77.8, 81.0] | 85.0 [83.6, 86.3] | 89.9 [88.8, 91.0] |
| 64 | 4 | 34.1 [32.3, 35.8] | 61.5 [59.7, 63.5] | 70.3 [68.5, 72.0] | 79.1 [77.5, 80.6] | 85.4 [84.1, 86.8] | 90.2 [89.0, 91.2] |
| 64 | 8 | 33.7 [32.0, 35.4] | 61.0 [59.0, 62.8] | 70.2 [68.4, 71.9] | 79.5 [77.8, 81.1] | 85.5 [84.1, 86.8] | 90.1 [88.9, 91.3] |
| 64 | 12 | 33.9 [32.0, 35.6] | 60.9 [59.0, 62.8] | 70.5 [68.6, 72.2] | 79.5 [77.8, 81.1] | 85.5 [84.1, 86.9] | 89.7 [88.5, 90.9] |
| 64 | 16 | 33.9 [32.1, 35.7] | 61.5 [59.6, 63.3] | 70.9 [69.0, 72.6] | 80.2 [78.5, 81.7] | 85.4 [83.9, 86.8] | 89.9 [88.7, 91.1] |
| 32 | 8 | 35.0 [33.2, 36.9] | 62.1 [60.2, 63.9] | 71.0 [69.2, 72.7] | 80.4 [78.7, 81.8] | 85.9 [84.5, 87.2] | 90.2 [89.0, 91.3] |
| 128 | 8 | 32.0 [30.3, 33.9] | 59.2 [57.3, 61.0] | 68.1 [66.3, 69.8] | 78.1 [76.4, 79.7] | 84.3 [82.8, 85.8] | 89.4 [88.2, 90.5] |

Recall is between 50% and 70% for list sizes of about 3 to 10 on this
data: about 61% at 5 and 70% at 10.

### What a list twice as long recovers

`(hit@2N − hit@N) / (1 − hit@N)`, in percent: of the items missed at
N, the share found by 2N.

| Heads | k | 1→2 | 2→4 | 4→8 | 8→16 | 16→32 | 32→64 | 64→128 | 50→100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none (frozen baseline) | – | 18 [16, 20] | 21 [19, 24] | 23 [20, 26] | 22 [19, 25] | 21 [17, 24] | 26 [22, 30] | 30 [25, 35] | 24 [20, 29] |
| 64 | 1 | 18 [17, 20] | 20 [18, 22] | 24 [22, 26] | 24 [21, 26] | 28 [24, 31] | 30 [27, 34] | 32 [27, 36] | 31 [27, 35] |
| 64 | 2 | 20 [18, 21] | 20 [18, 22] | 23 [20, 25] | 23 [21, 26] | 25 [22, 27] | 30 [27, 34] | 33 [29, 38] | 33 [29, 37] |
| 64 | 4 | 20 [18, 21] | 22 [20, 23] | 21 [19, 23] | 22 [20, 25] | 27 [24, 30] | 30 [27, 33] | 37 [32, 41] | 32 [29, 36] |
| 64 | 8 | 19 [17, 20] | 22 [20, 23] | 22 [20, 24] | 25 [22, 27] | 26 [23, 29] | 30 [27, 34] | 34 [30, 39] | 32 [28, 35] |
| 64 | 12 | 19 [17, 21] | 21 [19, 23] | 24 [22, 26] | 23 [20, 25] | 27 [24, 30] | 28 [25, 32] | 32 [28, 36] | 29 [25, 33] |
| 64 | 16 | 19 [17, 21] | 22 [20, 24] | 24 [21, 26] | 24 [22, 27] | 27 [24, 30] | 25 [22, 29] | 34 [30, 39] | 31 [27, 35] |
| 32 | 8 | 19 [18, 21] | 22 [20, 24] | 23 [21, 25] | 24 [21, 27] | 27 [24, 30] | 28 [25, 32] | 33 [28, 38] | 31 [26, 35] |
| 128 | 8 | 19 [17, 20] | 20 [18, 22] | 22 [20, 24] | 23 [21, 25] | 27 [24, 29] | 30 [27, 33] | 35 [31, 39] | 32 [29, 36] |

Each doubling recovers about a fifth of the remaining misses for short
lists and about a third near 100. The share rises slowly and never
gets large, which is why the 90% list is so much longer than the 50%
one. Doubling a list adds one to the base-2 log of its size. It is not
a bit of information about which folder is right.

### A log-logistic summary

`logit(recall) = a + b · ln N`, fitted to the six points above. This
is a summary of the curve. The list sizes above are measured, not read
off the fit.

| Heads | k | a | b | Max residual, points | Fitted N for 50% | Fitted N for 90% |
| --- | --- | --- | --- | --- | --- | --- |
| none (frozen baseline) | – | -0.55 [-0.63, -0.46] | 0.557 [0.530, 0.587] | 2.36 | 2.7 [2.3, 3.0] | 138 [110, 173] |
| 64 | 1 | -0.51 [-0.59, -0.43] | 0.598 [0.568, 0.626] | 1.01 | 2.4 [2.1, 2.7] | 93 [78, 116] |
| 64 | 2 | -0.57 [-0.65, -0.49] | 0.600 [0.575, 0.628] | 1.50 | 2.6 [2.3, 2.9] | 101 [83, 123] |
| 64 | 4 | -0.60 [-0.67, -0.52] | 0.611 [0.584, 0.639] | 1.97 | 2.7 [2.4, 3.0] | 97 [80, 116] |
| 64 | 8 | -0.61 [-0.69, -0.54] | 0.617 [0.588, 0.647] | 1.65 | 2.7 [2.4, 3.0] | 95 [79, 117] |
| 64 | 12 | -0.60 [-0.68, -0.52] | 0.610 [0.581, 0.638] | 1.59 | 2.7 [2.4, 3.0] | 98 [81, 120] |
| 64 | 16 | -0.59 [-0.67, -0.51] | 0.612 [0.581, 0.642] | 1.81 | 2.6 [2.3, 2.9] | 95 [78, 116] |
| 32 | 8 | -0.55 [-0.64, -0.47] | 0.608 [0.580, 0.641] | 1.58 | 2.5 [2.2, 2.8] | 92 [76, 112] |
| 128 | 8 | -0.70 [-0.78, -0.61] | 0.616 [0.586, 0.644] | 1.83 | 3.1 [2.8, 3.5] | 110 [92, 133] |

The fit is within 2.4 points of the measured recall at every point.
Its 90% list sizes agree with the measured ones to within the
intervals.

### Does KL track the true folder's probability or rank?

| Heads | k | Test KL | Mean −ln q(true) | Mean ln rank | Fitted centre −a/b |
| --- | --- | --- | --- | --- | --- |
| none (frozen baseline) | – | 2.239 [2.211, 2.266] | 4.837 [4.768, 4.905] | 1.802 [1.716, 1.885] | 0.980 [0.839, 1.114] |
| 64 | 1 | 1.713 [1.679, 1.747] | 4.500 [4.437, 4.562] | 1.662 [1.586, 1.739] | 0.862 [0.737, 0.977] |
| 64 | 2 | 1.545 [1.512, 1.580] | 4.521 [4.462, 4.585] | 1.694 [1.620, 1.774] | 0.951 [0.822, 1.073] |
| 64 | 4 | 1.496 [1.466, 1.529] | 4.511 [4.450, 4.576] | 1.694 [1.620, 1.770] | 0.976 [0.858, 1.091] |
| 64 | 8 | 1.474 [1.443, 1.505] | 4.534 [4.473, 4.599] | 1.697 [1.623, 1.772] | 0.996 [0.884, 1.111] |
| 64 | 12 | 1.475 [1.444, 1.505] | 4.533 [4.470, 4.598] | 1.697 [1.617, 1.773] | 0.984 [0.867, 1.102] |
| 64 | 16 | 1.470 [1.439, 1.500] | 4.519 [4.456, 4.585] | 1.684 [1.610, 1.761] | 0.961 [0.842, 1.080] |
| 32 | 8 | 1.547 [1.517, 1.576] | 4.533 [4.473, 4.598] | 1.656 [1.583, 1.734] | 0.908 [0.790, 1.026] |
| 128 | 8 | 1.428 [1.394, 1.463] | 4.527 [4.464, 4.591] | 1.777 [1.706, 1.857] | 1.131 [1.015, 1.246] |

Across the nine rows:

| | Value | 95% interval |
| --- | --- | --- |
| Correlation of test KL with mean −ln q(true) | 0.92 | 0.86 to 0.95 |
| Correlation of test KL with mean ln rank | 0.54 | 0.11 to 0.77 |
| Correlation of test KL with the fitted centre −a/b | −0.23 | −0.61 to 0.28 |
| Slope of mean −ln q(true) on mean ln rank | 1.57 | 0.88 to 1.90 |

- **The 0.92 comes from one row.** The frozen baseline is worse on
  both KL and true-folder probability. Among the eight settings with
  the layer the correlation is −0.68: KL ranges from 1.43 to 1.71 while
  mean `−ln q(true)` stays between 4.50 and 4.53.
- **So the KL differences between layer settings are not about the
  true folder.** Its probability and its rank barely move. What moves
  is the mass on nearby folders, which the soft teacher rewards and
  recall does not see. The hops of the pick show the same thing.
- **KL and top-1 run opposite ways among the layer settings**, with a
  correlation of +0.93 between test KL and hit@1: the settings with
  lower KL have lower top-1.
- **The tail does not explain it.** The slope `b` is 0.60 to 0.62 for
  every layer setting, with overlapping intervals, and the 90% list
  sizes are the same. The intercept `a`, the left end, falls from
  −0.51 at k = 1 to about −0.60 at k = 4 and above. So more heads mixed
  costs a little at the left end and buys nothing in the tail.
- The fitted centre is not a useful proxy for KL here.

### Not measured

How often a paging LLM actually files correctly: whether it opens the
next page when the true folder is absent, and whether it picks the
right folder when it is present. Recall of the shortlist is an upper
bound on that, not an estimate of it.

## Routing temperature: a diagnostic on saved parameters

Both sweeps above used a routing temperature of 0.1, so k and
temperature were confounded: the best k found holds only at 0.1. This
diagnostic takes the three 64-head, k = 16 models trained at 0.1 and
evaluates them at other routing temperatures, with no training. The
teacher's temperature stays at 1.0.

**It shows what temperature does to the mix of a model trained with
many heads. It does not show what a model trained at that temperature,
or with fewer heads, would do**, because those learn different keys
and values. Retraining at each temperature, and with a learned
temperature, is a separate experiment.

"Effective heads" is the exponential of the entropy of the head
weights. Ranges in brackets are over the three seeds.

| Routing temperature | Top head weight | Effective heads | Test KL | Test top-1 | Hops of pick | hit@10 | hit@50 | hit@120 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 0.901 (0.898–0.904) | 1.377 (1.364–1.390) | 2.151 (2.149–2.153) | 0.060 (0.058–0.063) | 4.902 (4.727–5.001) | 29.7 (28.8–30.2) | 53.2 (52.5–54.2) | 67.2 (66.5–68.0) |
| 0.03 | 0.695 (0.693–0.698) | 2.980 (2.944–2.999) | 1.836 (1.833–1.841) | 0.115 (0.109–0.119) | 4.304 (4.133–4.404) | 41.4 (41.1–41.9) | 66.3 (65.8–67.0) | 79.0 (78.3–79.7) |
| 0.1 | 0.265 (0.264–0.267) | 11.113 (11.077–11.160) | 1.470 (1.467–1.473) | 0.339 (0.336–0.344) | 2.775 (2.753–2.797) | 70.9 (70.5–71.4) | 85.4 (85.3–85.5) | 91.1 (91.0–91.2) |
| 0.3 | 0.109 (0.108–0.109) | 15.419 (15.411–15.428) | 1.785 (1.783–1.789) | 0.322 (0.318–0.327) | 3.236 (3.155–3.285) | 67.9 (67.7–68.2) | 83.5 (82.9–83.9) | 89.9 (89.7–90.1) |
| 1 | 0.074 (0.074–0.074) | 15.953 (15.952–15.953) | 2.024 (2.017–2.033) | 0.288 (0.285–0.291) | 3.740 (3.665–3.846) | 63.0 (62.3–63.8) | 79.7 (79.4–80.1) | 87.0 (86.7–87.6) |

Spread across test items, seeds pooled (10th / 25th / 50th / 75th /
90th percentile):

| Routing temperature | Effective heads | Top head weight | Items using ≤ 2 heads | Items using ≥ 12 heads |
| --- | --- | --- | --- | --- |
| 0.01 | 1.0 / 1.0 / 1.1 / 1.6 / 2.1 | 0.64 / 0.86 / 0.99 / 1.00 / 1.00 | 87% | 0% |
| 0.03 | 1.2 / 1.5 / 2.4 / 3.8 / 5.6 | 0.39 / 0.51 / 0.71 / 0.90 / 0.97 | 38% | 0% |
| 0.1 | 7.5 / 9.4 / 11.5 / 13.1 / 14.2 | 0.15 / 0.18 / 0.24 / 0.33 / 0.42 | 0% | 42% |
| 0.3 | 14.9 / 15.2 / 15.5 / 15.7 / 15.8 | 0.09 / 0.09 / 0.10 / 0.12 / 0.14 | 0% | 100% |
| 1 | 15.9 / 15.9 / 16.0 / 16.0 / 16.0 | 0.07 / 0.07 / 0.07 / 0.08 / 0.08 | 0% | 100% |

The cosine gaps between the 16 chosen heads do not depend on the
temperature (same percentiles):

- best minus second best: 0.007 / 0.020 / 0.047 / 0.087 / 0.129
- best minus 16th: 0.156 / 0.195 / 0.244 / 0.300 / 0.351
- 19% of items have a best-minus-second gap of at least 0.1.

Median effective heads, by an item's best-minus-second gap:

| Routing temperature | lowest quarter (0.000–0.020) | second quarter (0.020–0.047) | third quarter (0.047–0.087) | 75th–90th (0.087–0.129) | top tenth (0.129–0.312) | Rank correlation, gap vs effective heads |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 2.0 | 1.2 | 1.0 | 1.0 | 1.0 | -0.99 |
| 0.03 | 4.1 | 3.2 | 2.1 | 1.3 | 1.1 | -0.83 |
| 0.1 | 12.5 | 12.3 | 11.6 | 10.1 | 8.1 | -0.47 |
| 0.3 | 15.6 | 15.6 | 15.5 | 15.4 | 15.2 | -0.33 |
| 1 | 16.0 | 16.0 | 16.0 | 16.0 | 15.9 | -0.27 |

- **At the trained temperature the mix is spread.** The top head has
  about a quarter of the weight and about 11 of the 16 heads
  contribute. No item uses as few as two.
- **Most items have no clear match.** The typical gap between the two
  best heads is under 0.05, which at 0.1 gives the best head about 1.6
  times the runner-up's weight.
- **Items with a clear match use fewer heads, but still about 8** at
  0.1. The other heads are close enough to keep pulling weight.
- **At 0.03 the number of heads follows the gap**, from about 4 down
  to 1. At 0.3 and above every item uses nearly all 16, and at 0.01
  nearly every item uses one.
- **Sharpening the temperature on this model breaks it.** At 0.01
  top-1 falls to 6%, where the model trained at k = 1 has 36%. The
  values were trained to be averaged, with a mixing weight near 19.

## What was run

- **Tree and text:** WordNet 3.0 nouns, the subtree under "whole, unit"
  (offset 00003553), with each synset's first hypernym as its parent.
  The 6,174 synsets that have children are the folders, named by their
  lemmas. The 21,283 synsets without children are the items, filed in
  their parent, with the text "lemmas: definition". Maximum depth 15.
- **Vectors:** `all-MiniLM-L6-v2`, the ONNX copy at
  `chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz`
  (sha256 `913d7300…16ec3`), mean pooled, unit length, at most 256
  tokens.
- **Split:** one fixed random split, 17,026 train, 2,128 held-out,
  2,129 test.
- **Candidates:** all 6,174 folders for every item.
- **Baseline:** `w · clip_log(cosine(item, folder title))` with `w` the
  only parameter.
- **Layer:** one head per cluster. Clusters are spherical k-means over
  the training items' vectors. Keys and values both start at the
  unit-length centroids and train freely; values are rescaled to unit
  length after each update. A query's 4 best keys by cosine are chosen,
  weighted by `softmax(cosine / 0.1)`, and the weighted values are
  added to the frozen vector times a learned mixing weight that starts
  at zero. Every run therefore starts exactly at the baseline.
- **Objective:** mean over items of KL between `softmax(−hops)` and the
  student's softmax, temperature 1. Hops are exact tree distances. The
  key penalty is the margin form on the 4 chosen keys, threshold 0.9,
  weight 1. No L2 term.
- **Optimizer:** Adam, batch 256, 100 epochs, learning rate 0.05 for
  the two scalars and 3e-4 for the tables.

## Limits

- One public dataset. WordNet definitions are not bookmarks, and this
  tree is deeper and more regular than a personal folder tree.
- The baseline has one parameter and the layer has up to 786,000. The
  sweep shows the layer helps on this objective. It does not show the
  layer is better than another model of the same size, such as a
  learned linear projection. That comparison was not run.
- The table learning rate was chosen on the held-out split at 256 heads
  (1e-4, 3e-4 and 1e-3 tried, 30 epochs). The test column was not used
  for any choice.
- The attention temperature, the penalty weight and the threshold were
  not varied. `k` was varied only at 64 heads, and the head count at
  k = 8 only.

## Check against SWI

`model.py` is the layer in JAX. `sweep_spec.pl` is the same layer as a
spec for `declarative_model_spec.pl`. On the 15-folder, 24-item
synthetic demo fixture, with parameters moved off their starting point:

```text
selected heads identical: True
max |JAX - SWI| logits        1.78e-15
max |JAX - SWI| per-query KL  6.66e-16
max |JAX - SWI| key_overlap   5.64e-18
max |JAX - SWI| total loss    1.11e-16
|JAX grad - SWI finite difference| d/d w_embed   8.18e-12
|JAX grad - SWI finite difference| d/d mix       8.27e-13
|JAX grad - SWI finite difference| d/d key[3,2]  3.65e-12
|JAX grad - SWI finite difference| d/d val[5,1]  4.02e-12
PASS
```

`declarative_model_spec.pl` rejects the proposed `unit_rows`
constraint, so the check substitutes `signed` for it. `dm_loss/3` does
not read `student_term/4`, so the check adds the penalty term itself.
The sweep itself runs in float32 and was not compared with SWI.

## Layer vocabulary check

A separate check from the sweep. `layers_spec.pl` is two stacked
routing blocks that use every building block asked about: softmax and
per-head sigmoid routing, a mixing weight, renormalising, RMSNorm and
LayerNorm, a GELU MLP and a SwiGLU feed-forward, residuals, and margin
penalties on keys and on gate pre-activations. `layers.py` is the same
model in JAX. Which blocks were already expressible and which were
added is tabulated in the proposal under "Layer vocabulary: what can be
written today". No model with these blocks was trained.

```text
SWI total 6.72185446 over 24 queries; key_overlap nonzero for 8, gate_margin for 24
max |JAX - SWI| logits        2.22e-15
max |JAX - SWI| per-query KL  7.77e-16
max |JAX - SWI| key_overlap   1.28e-17
max |JAX - SWI| gate_margin   9.95e-14
max |JAX - SWI| total loss    4.44e-15
17 gradient points, largest |JAX grad - SWI finite difference| 3.68e-10
PASS
```

```bash
swipl -q -g "layers_fixture:main('/tmp/layers.json')" -t halt \
    prototypes/embedding_student_sweep/check_layers.pl
python3 prototypes/embedding_student_sweep/check_layers.py /tmp/layers.json
```

## Reproduce

Python 3 with `numpy`, `jax`, `onnxruntime` and `tokenizers`; SWI-Prolog
9 for the check. From the repository root:

```bash
# 1. Fixture: WordNet's data.noun and the extracted MiniLM ONNX folder.
python3 prototypes/embedding_student_sweep/build_data.py \
    --wordnet-noun /path/to/wordnet/data.noun \
    --model-dir /path/to/onnx --out /tmp/fixture.npz

# 2. Check the JAX model against SWI.
swipl -q -g "parity_fixture:main('/tmp/parity.json')" -t halt \
    prototypes/embedding_student_sweep/check_parity.pl
python3 prototypes/embedding_student_sweep/check_parity.py /tmp/parity.json

# 3. The sweep (about an hour on 4 cores), then the table.
python3 prototypes/embedding_student_sweep/sweep.py \
    --data /tmp/fixture.npz --out /tmp/results.json
python3 prototypes/embedding_student_sweep/summarize.py /tmp/results.json

# 4. Recall by list size. test_items_k_sweep.npz holds the rank of the
#    true folder for every test item, row and seed, so this step needs
#    no training. To regenerate that file, run sweep.py with --save-dir
#    and then eval_checkpoints.py.
python3 prototypes/embedding_student_sweep/analyze_recall.py \
    --items prototypes/embedding_student_sweep/test_items_k_sweep.npz \
    --out /tmp/recall.json

# 5. The routing-temperature diagnostic, on parameters saved by step 3
#    run with --heads 64 --k 16 --save-dir /tmp/ckpt.
python3 prototypes/embedding_student_sweep/temperature_diagnostic.py \
    --data /tmp/fixture.npz --ckpt-dir /tmp/ckpt --out /tmp/diagnostic.json
```

WordNet is at
`raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip`.
