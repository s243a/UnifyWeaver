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
```

WordNet is at
`raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip`.
