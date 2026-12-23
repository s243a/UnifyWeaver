# Observed word sense embedding

For each made-up sentence with a target word, BERT's embedding with the
word masked (`a`) and with it present (`b`), and the unit vector halfway
along the rotation between them, `o = (â + b̂)/|â + b̂|`. One vector per
sentence. The design, the corpus and the gates are in
[`PLAN.md`](PLAN.md), fixed with dot before the run; the a priori
counterpart is [`SENSE_EMBEDDINGS.md`](../wam_circuit_grammar_register/SENSE_EMBEDDINGS.md) (#4578).

## Result (bert-base-uncased, John's PC, Dec 23)

Pooled `o` (the predeclared primary: mean of last-layer states over the
sentence) passes M1 and M2 and fails M3:

| Gate | Result | Threshold | Pass |
|---|---|---|---|
| M1 clusters by sense, ARI macro over sick, cool, can, fly | 0.82 (sick + cool alone 0.65) | ≥ 0.5 | yes, but register-driven for sick |
| M2 held-out nearest-centroid accuracy, macro | 0.94 (sick + cool 0.91; majority 0.50) | ≥ 0.8 | yes |
| M3-alignment, crossed concept contrast, cool | 0.094 [0.059, 0.124] | > 0, interval > 0 | yes |
| M3-alignment, crossed concept contrast, sick | 0.022 [−0.023, 0.076] | > 0, interval > 0 | **no** |
| M3 trained-weight increment over random-init mean, cool | +0.093 [0.059, 0.121] | > 0, interval > 0 | yes |
| M3 trained-weight increment, sick | +0.018 [−0.026, 0.067] | > 0, interval > 0 | **no** |

No predeclared row was refused (0 of 400 in every model). Intervals are
95% template-bootstrap intervals (1000 draws, the same draws for every
model and arm).

- **sick's pooled clusters align more strongly with register than with
  sense.** ARI against register is 0.81, against sense 0.48; within casual
  sentences alone the sense ARI is 0.25. Held-out sense accuracy for sick
  is still 0.90. These are clustering and classification results, not a
  principal-component analysis.
- **The pooled endpoints are close together.** Median `cos(â, b̂)` is
  0.90 (5–95%: 0.81–0.93), so `o` is a median 13° from each endpoint. In
  the pooled readout `o` adds +0.027 [0.018, 0.033] over `â` for cool and
  nothing for sick (−0.007 [−0.028, 0.010]); `b̂` alone is higher than `o`
  for cool.
- **The token readout (predeclared secondary, not a substitute)** does
  much better on every test: ARI 0.99 (sick by sense 1.00, by register
  0.35), held-out 0.99, crossed contrasts cool 0.202 [0.159, 0.227] and
  sick 0.161 [0.106, 0.213]. Median `cos(â, b̂)` there is 0.53, so `o` is
  29° from each endpoint. But the masked token alone does as well or
  better at recovering senses (ARI 1.00, held-out 0.994, against the
  midpoint's 0.987 and 0.989). On the concept contrasts the midpoint beats
  the masked token for cool by +0.087 [0.064, 0.103] but trails the
  present token by −0.070 [−0.091, −0.044]; for sick it beats the present
  token by +0.056 [0.015, 0.092] and does not beat the masked one
  (−0.005 [−0.030, 0.022]). So good token sense recovery is not evidence
  that the midpoint improves on both of its endpoints.
- **Random-weight BERTs** (three init seeds, same tokenizer) score ARI
  0.08–0.16, held-out 0.56–0.69 and crossed contrasts within ±0.04 of 0.
  That supports a contribution from the learned weights; it does not
  isolate how much of the result word overlap explains.
- **Rotation analogue.** For pooled `o`, the offset of each anchored sense
  from its word's centre points toward its anchor (cosine 0.63 chilly to
  cold, 0.37 excellent to awesome, 0.13 great to awesome); token `o` gives
  0.63, 0.45, 0.37.
- **Matched-frame diagnostic** (both anchors in the same neutral frames):
  pooled `o` crossed contrast 0.038 cool, 0.004 sick; token `o` 0.116 and
  0.125.

### Figures

Each word's `o` projected onto its own first two principal components,
coloured by gold sense. In the pooled readout some casual "ill"
sentences sit among the "great" ones; in the token readout the senses of
all four words separate.

![pooled o, PCA per word](results/observed_o_pca_pooled.png)

![token o, PCA per word](results/observed_o_pca_token.png)

### `o` by model and readout

| Model | Readout | Q1 ARI, 4 words | Q1 ARI, sick+cool | Q2 held-out acc | Q3 crossed, cool | Q3 crossed, sick |
|---|---|---|---|---|---|---|
| bert-base-uncased | pooled | 0.82 | 0.65 | 0.94 | 0.094 [0.059, 0.124] | 0.022 [-0.023, 0.076] |
| bert-base-uncased | token | 0.99 | 0.97 | 0.99 | 0.202 [0.159, 0.227] | 0.161 [0.106, 0.213] |
| random init 0 | pooled | 0.11 | 0.09 | 0.61 | 0.002 [-0.001, 0.005] | 0.005 [-0.002, 0.011] |
| random init 0 | token | 0.16 | 0.11 | 0.67 | -0.001 [-0.020, 0.019] | -0.019 [-0.070, 0.023] |
| random init 1 | pooled | 0.08 | 0.05 | 0.56 | 0.001 [-0.001, 0.004] | 0.003 [-0.005, 0.010] |
| random init 1 | token | 0.15 | 0.15 | 0.68 | -0.004 [-0.022, 0.016] | -0.032 [-0.092, 0.017] |
| random init 2 | pooled | 0.15 | 0.10 | 0.64 | 0.001 [-0.002, 0.004] | 0.006 [-0.000, 0.012] |
| random init 2 | token | 0.15 | 0.13 | 0.69 | -0.004 [-0.019, 0.009] | -0.024 [-0.077, 0.020] |

### Arms of the trained model

| Readout | Arm | ARI sick (sense) | ARI sick (register) | ARI cool | ARI can | ARI fly | Q2 sick | Q2 cool | crossed cool | crossed sick |
|---|---|---|---|---|---|---|---|---|---|---|
| pooled | o (midpoint) | 0.48 | 0.81 | 0.81 | 1.00 | 1.00 | 0.90 | 0.92 | 0.094 | 0.022 |
| pooled | â (masked) | 0.48 | 0.48 | 0.48 | 0.85 | 1.00 | 0.89 | 0.91 | 0.067 | 0.029 |
| pooled | b̂ (present) | 0.48 | 0.81 | 0.81 | 1.00 | 1.00 | 0.92 | 0.92 | 0.122 | 0.007 |
| pooled | d (tangent, expl.) | 0.48 | 0.48 | 0.85 | 1.00 | 1.00 | 0.89 | 0.94 | 0.111 | -0.051 |
| pooled | o centred (expl.) | 0.48 | 0.81 | 0.81 | 1.00 | 1.00 | 0.89 | 0.92 | 0.825 | 0.272 |
| token | o (midpoint) | 1.00 | 0.35 | 0.95 | 1.00 | 1.00 | 1.00 | 0.96 | 0.202 | 0.161 |
| token | â (masked) | 1.00 | 0.35 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 0.115 | 0.167 |
| token | b̂ (present) | 0.81 | 0.48 | 0.81 | 1.00 | 1.00 | 0.97 | 0.92 | 0.272 | 0.105 |
| token | d (tangent, expl.) | 0.95 | 0.32 | 0.81 | 1.00 | 1.00 | 0.99 | 0.93 | 0.198 | 0.020 |
| token | o centred (expl.) | 1.00 | 0.35 | 0.95 | 1.00 | 1.00 | 1.00 | 0.96 | 0.704 | 0.326 |

`can` and `fly` are part-of-speech controls; they carry no claim about
senses within one part of speech. Centred `o` and the tangent `d` are
exploratory. The centred arm's contrasts are on a different scale (the
centring removes the shared direction that dominates raw BERT vectors),
so only its sign is comparable.

### Not covered

- One model, one layer (the last), one made-up corpus of 400 sentences;
  M3 is conditional on this corpus and this null ensemble.

Receipt (in the JSON): corpus SHA-256 `ac7cd1ca…66ed05`, bert-base-uncased
commit `86b5e093…`, tokenizer vocabulary hash `25ce4a77…`, torch
2.13.0+cu130, transformers 5.14.1, null init seeds 0–2, bootstrap seed
12345, splits per seed. Runtime 49 s on the GTX 1660 SUPER. The figures
come from a rerun with `--revision` pinned to the same commit (c30c7e1),
whose gate numbers, per-model scores and bootstrap samples are identical
to the first run (d50fb34).

## Next (dot's suggestion, not yet planned)

Preregister the target-token readout on a fresh corpus, balanced within
each sense × register cell, with disjoint template families and
independent anchor contexts. Keep `â`, `b̂` and `o` on identical splits
with the paired nulls, and judge sense recovery separately from a
predeclared criterion for the midpoint improving on both endpoints. A
context-only pool (excluding the target position) is a worthwhile
secondary ablation.

## Reproduce

```
python3 examples/observed_word_sense/observed_sense.py --model bert-base-uncased \
  --revision 86b5e0934494bd15c9632b12f734a8a67f723594 --device cuda \
  --out examples/observed_word_sense/results/observed_sense_bert_base.json \
  --fig-dir examples/observed_word_sense/results
python3 -m unittest tests.test_observed_word_sense -v   # CPU, tiny random BERTs
```
