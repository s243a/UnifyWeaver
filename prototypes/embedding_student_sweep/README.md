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

## Frozen input encoders compared

**With the 64-head layer, e5-base-v2 is the best frozen input, with
nomic-embed-text-v1.5 close behind. Both clearly beat MiniLM on every
column.** The two plain masked-language models, ModernBERT-base and
bert-base-uncased, are far behind on rank even where their KL looks
good.

Same fixture text (`text_sha256` cfb2673a…), split, seeds, objective
and optimizer as the k sweep; the chosen layer (64 heads, k = 12, key
penalty on) and the frozen baseline. Only the vectors change. They are
built by [`build_data_encoders.py`](build_data_encoders.py): mean
pooling over the attention mask, L2 normalized, 256 tokens, with the
prefixes each model card asks for (e5 `query:` / `passage:`, nomic
`search_query:` / `search_document:`). ModernBERT-base and
bert-base-uncased have no sentence training and are mean pooled as
they are. MiniLM was rebuilt through the same script, and its rows
reproduce the k sweep (held-out KL 2.217 baseline, 1.469 at 64/12).

Mean of seeds 1–3; the range over seeds is in brackets where it is not
zero. KL is held-out and test; top-1, hops and hit@N are on the 2,129
test items. Raw rows: `results_encoder_<name>.json`.

| Encoder (dim) | Layer | Held-out KL | Test KL | Top-1 | Hops of pick | Hit@10 | Hit@50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM-L6-v2 (384) | none | 2.217 | 2.239 | 0.343 | 3.53 | 0.696 | 0.834 |
| MiniLM-L6-v2 (384) | 64, k = 12 | 1.469 (1.464–1.474) | 1.474 | 0.340 | 2.78 | 0.704 | 0.855 |
| e5-base-v2 (768) | none | 2.023 | 2.046 | 0.356 | 3.27 | 0.708 | 0.855 |
| **e5-base-v2 (768)** | 64, k = 12 | **1.160** (1.157–1.164) | **1.178** | **0.409** | **2.20** | **0.781** | **0.917** |
| nomic-embed-text-v1.5 (768) | none | 2.440 | 2.453 | 0.255 | 4.19 | 0.575 | 0.742 |
| nomic-embed-text-v1.5 (768) | 64, k = 12 | 1.172 (1.171–1.172) | 1.193 | 0.386 | 2.29 | 0.775 | 0.906 |
| ModernBERT-base (768) | none | 3.304 | 3.312 | 0.030 | 7.47 | 0.085 | 0.150 |
| ModernBERT-base (768) | 64, k = 12 | 1.924 (1.923–1.925) | 1.935 | 0.109 | 4.34 | 0.320 | 0.532 |
| bert-base-uncased (768) | none | 3.152 | 3.149 | 0.062 | 5.80 | 0.171 | 0.270 |
| bert-base-uncased (768) | 64, k = 12 | 1.390 (1.384–1.399) | 1.395 | 0.187 | 3.24 | 0.507 | 0.735 |

What the table shows:

- **e5 is best on every column with the layer.** Against MiniLM it
  lowers held-out KL from 1.47 to 1.16, raises top-1 from 0.34 to
  0.41 and hit@10 from 0.70 to 0.78, and brings the pick from 2.8 to
  2.2 hops. Without the layer e5 is only a little ahead of MiniLM.
- **nomic gains the most from the layer.** As a frozen baseline it is
  worse than MiniLM (top-1 0.26), and with the layer it is within
  about 0.02 of e5 on every column.
- **The layer helps the two trained 768-d embedders on top-1, unlike
  MiniLM.** MiniLM's top-1 does not move (0.343 → 0.340); e5 gains
  0.05 and nomic 0.13.
- **KL and rank disagree for the untrained encoders.** bert-base-uncased
  with the layer has a lower KL than MiniLM (1.39 vs 1.47) but much
  lower top-1 (0.19) and hit@10 (0.51). A raw MLM's mean-pooled
  vectors let the layer learn a smooth spread over nearby folders but
  not which folder is right. KL alone would rank BERT above MiniLM.
- **Width is not separated from training.** MiniLM is 384-d and the
  others 768-d. The raw 768-d models do far worse than MiniLM, so
  width alone does not explain e5 and nomic, but a 384-d e5
  (e5-small-v2) would separate the two.
- **Most layer runs were still improving near epoch 100.** Best epochs
  were 92 to 100: MiniLM 92, 99, 99; e5 99, 99, 100; nomic 95, 97,
  100; ModernBERT 100 in all three; BERT 96, 98, 99. These are
  fixed-budget results (100 epochs) on one split, not converged ones.

**Status (dot's review, Dec 19, before the follow-up below).** Use e5
as the lead encoder for the next experiment, not yet the default: it beats MiniLM at hit@10 by 7.2
to 8.1 points in every seed, but nomic by only 0.3 to 0.9. Before
changing the default: a fresh matched split with per-query ranks
saved, pinned model and tokenizer revisions, truncation rates per
tokenizer, and, if the e5–nomic call matters, longer training for
those two under a stated budget and validation stopping rule, with
shortlist recall as the main metric. nomic's vectors here are the
layer-normed full-width variant from its model card. ModernBERT-base
and bert-base-uncased are controls, not tuned retrieval baselines.
e5-small-v2 would be a useful 384-d comparator, but not a width-only
ablation.

Run on the PC's CPU (JAX 0.6.2), offline from the local model cache,
one sweep at a time; training time per layer run was about 170 s for
MiniLM and 275–310 s for the 768-d encoders. No checkpoints were saved.

### Follow-up: fresh split, 300 epochs, selection by held-out recall

**On a previously unused split seed of the same corpus, e5-base-v2 is
ahead of nomic as well as MiniLM: +2.4 points of test hit@10 over
nomic (95% interval +1.0 to +3.7, ahead in every seed) and +9.6 over
MiniLM.** e5-small-v2 sits between them: e5-base also beats e5-small,
and e5-small beats MiniLM at the same 384 dimensions. e5-base and
e5-small differ in more than width.

**Decision (dot's review, Dec 19):** e5-base-v2 is the default frozen
input for the WordNet hit@10 student experiment, with the epoch chosen
by held-out hit@10. This is not yet a Pearltrees default or a reliable
90% shortlist size; if the operating target is hit@50 or reliable 90%,
choose the epoch for that target instead.

The rule was set before the runs (dot's review): split seed 2 (never
used before), 64 heads, k = 12, key penalty on, seeds 1–3, a fixed
budget of 300 epochs, and the primary metric is test hit@10 at the
epoch with the best held-out hit@10 (`--select-hits 10`). KL is
reported separately, at its own best held-out epoch. Per-test-item
ranks for every run and selection are in `ranks_encoder_fresh_<name>.npz`.

**Fixture checks** ([`encoder_fixture_check.txt`](encoder_fixture_check.txt),
[`compare_fixtures.py`](compare_fixtures.py)): folder and query ids in
order, tree, true folders and text hash are identical in all five
files. No text was cut at 256 tokens by any tokenizer. Revisions are
recorded (e5-base f52bf8ec, e5-small ffb93f3b, nomic e9b67630). The
MiniLM revision is **unresolved**: its cached snapshot is incomplete, so
the builder recorded `unresolved: IncompleteSnapshotError`, though the
weights loaded. nomic loaded without remote code (the architecture
built into transformers 5.14) matches its remote-code vectors at
cosine 1.000000 to six decimals on every vector; that is parity to six
decimals, not a bitwise check. The native path is the recommended one.

| Encoder (dim) | Test hit@1 | **Test hit@10** | Test hit@50 | Epochs chosen (hit@10) | Held-out KL (own epoch) | Test KL |
| --- | --- | --- | --- | --- | --- | --- |
| **e5-base-v2 (768)** | **0.428** | **0.792** (0.790–0.793) | **0.914** | 77, 62, 58 | **1.133** | **1.140** |
| nomic-embed-text-v1.5 (768) | 0.389 | 0.768 (0.764–0.774) | 0.898 | 88, 45, 57 | 1.168 | 1.169 |
| e5-small-v2 (384) | 0.380 | 0.750 (0.749–0.751) | 0.884 | 41, 94, 227 | 1.459 | 1.455 |
| MiniLM-L6-v2 (384) | 0.338 | 0.696 (0.692–0.701) | 0.851 | 18, 30, 18 | 1.503 | 1.495 |

Paired differences, same 2,129 test items (identical `test_items` in
every rank file, checked by [`compare_ranks.py`](compare_ranks.py)
after the ordered fixture checks), each encoder's ranks kept separate,
averaged over the three seeds per item. The 95% interval comes from
resampling items: it is the uncertainty on this split with these three
seeds, not variation across splits.

| Pair | Hit@10 | Hit@50 | Per seed (hit@10) |
| --- | --- | --- | --- |
| e5 − nomic | +2.4 (+1.0 to +3.7) | +1.6 (+0.6 to +2.6) | +2.5, +3.0, +1.6 |
| e5 − e5-small | +4.2 (+2.8 to +5.6) | +2.9 (+2.0 to +4.0) | +4.3, +4.2, +4.0 |
| e5-small − MiniLM | +5.4 (+3.8 to +7.0) | +3.3 (+2.1 to +4.5) | +5.7, +5.0, +5.5 |
| e5 − MiniLM | +9.6 (+7.9 to +11.3) | +6.2 (+5.0 to +7.5) | +10.0, +9.2, +9.6 |

What it shows:

- **e5-base-v2 is the best frozen input on this fixture.** The 100-epoch
  sweep had it 0.3 to 0.9 points ahead of nomic; with recall as the
  selection rule on a fresh split the gap is 2.4 points and holds in
  every seed.
- **e5-base also beats e5-small** by 4.2 points, and e5-small beats
  MiniLM by 5.4 at the same 384 dimensions. e5-base and e5-small differ
  in depth and training as well as width, so this does not isolate
  width.
- **Recall peaks early and KL keeps improving.** The held-out hit@10
  best comes at epoch 18 to 94 (one run 227), while held-out KL is
  still falling at 170 to 300. MiniLM's recall peaks by epoch 30. So
  "still improving at epoch 100" in the first sweep was true of KL,
  not of shortlist recall: training longer for KL trades away recall,
  and the epoch should be chosen on the metric the system uses.
- **These are one WordNet fixture's numbers**, not a Pearltrees filing
  result.

Commands (PC, offline with `HF_HUB_OFFLINE=1`, CPU sweeps), with the
revisions these results used:

```bash
B="python3 build_data_encoders.py --wordnet-noun data.noun --device cuda"
$B --encoder e5      --revision f52bf8ec8c7124536f0efb74aca902b2995e5bcd --out $S/e5.npz
$B --encoder e5small --revision ffb93f3bd4047442299a41ebb6fa998a38507c52 --out $S/e5small.npz
$B --encoder nomic   --revision e9b6763023c676ca8431644204f50c2b100d9aab --no-remote-code --out $S/nomic.npz
$B --encoder minilm  --out $S/minilm.npz      # revision unresolved in the local cache
python3 compare_fixtures.py $S/*.npz          # task arrays must match before training
for e in e5 nomic e5small minilm; do
  python3 sweep.py --data $S/$e.npz --split-seed 2 --heads 64 --k 12 --lams 1.0 \
      --seeds 1 2 3 --epochs 300 --select-hits 10 50 --no-baseline \
      --out results_encoder_fresh_$e.json --save-ranks ranks_encoder_fresh_$e.npz
done
python3 compare_ranks.py ranks_encoder_fresh_e5.npz ranks_encoder_fresh_nomic.npz --select hit10
```

The runs above used nomic through its remote code; the native command
is the recommended one, and its vectors matched to six decimals.

### Frozen Qwen2.5-Coder-0.5B

**Frozen Qwen2.5-Coder-0.5B is far behind every trained sentence
embedder here: test hit@10 0.335 against e5-base's 0.792 (−45.6
points, 95% interval −47.8 to −43.6), and 36 points behind MiniLM.**
It sits with the raw masked-language models of the first sweep, which
fits: it is a code LM with no sentence-embedding training, used frozen.

Same rule as the follow-up above (split seed 2, 64 heads, k = 12,
seeds 1–3, 300 epochs, hit@10 chosen on held-out hit@10, KL at its own
epoch). Vectors: last hidden state after Qwen's final norm, masked
mean pooling (#4486's synthetic pooler comparison had mean level with
position-weighted and ahead of the last token), L2 normalized, no
prefix or template, 896 dimensions. Fixture check:
[`qwen_fixture_check.txt`](qwen_fixture_check.txt): task arrays match
MiniLM's, nothing cut at 256 tokens. The build asked for revision
8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301; the recorded revision reads
`unresolved` because the local cache snapshot is incomplete, so the
revision is requested but unverified.

Hit@1 and hit@10 are at each run's best held-out hit@10 epoch; hit@50
is at its own best held-out hit@50 epoch; KL and hops at the best
held-out KL epoch.

| Encoder (dim) | Test hit@1 | Test hit@10 | Test hit@50 | Epochs chosen (hit@10) | Held-out KL | Test KL | Hops of pick |
| --- | --- | --- | --- | --- | --- | --- | --- |
| e5-base-v2 (768) | 0.428 | 0.792 | 0.913 | 77, 62, 58 | 1.133 | 1.140 | 2.25 |
| MiniLM-L6-v2 (384) | 0.338 | 0.696 | 0.851 | 18, 30, 18 | 1.503 | 1.495 | 2.89 |
| Qwen2.5-Coder-0.5B (896) | 0.109 | 0.335 (0.328–0.340) | 0.582 | 189, 257, 282 | 1.607 | 1.617 | 4.03 |

Paired with `compare_ranks.py` at the hit@10-selected epochs (same
2,129 test items, seeds averaged, item bootstrap): Qwen − e5 −45.6
hit@10 and −33.6 hit@50; Qwen − nomic
−43.3; Qwen − e5-small −41.4; Qwen − MiniLM −36.0. Every seed agrees.

- **Qwen learns slowly.** Its best held-out hit@10 came at epochs 189 to
  282 and its best KL at 291 to 298. Training beyond 300 epochs was not
  tested.
- **This is frozen Qwen with masked mean pooling only**, a reasonable
  baseline and not a verdict on decoder models. Last-token pooling with
  an end-of-text token or an instruction template are different frozen
  setups, to be chosen on validation if revisited; Qwen with LoRA
  (#4486's phase 5) is untested here. As a frozen input for this
  student, e5-base stays the default (dot's review, Dec 19).

### Training e5's query side (unfreezing the top blocks)

**Training the top transformer block of e5-base's query tower adds
4.5 points of test hit@10 over frozen e5 (0.840 against 0.796), and a
second block adds 1.2 more (0.852). At the same epochs, hit@50 shows no
detectable net change (0.914 / 0.914 / 0.914).** This follows John's
idea (Dec 19) of unfreezing layers, run as dot's plan: hop teacher and
KL unchanged so the gain can be traced to the encoder alone.

Setup: [`unfreeze_e5.py`](unfreeze_e5.py). The query and folder towers
start from the same e5-base-v2 snapshot
(f52bf8ec8c7124536f0efb74aca902b2995e5bcd); folder vectors stay frozen,
and the top N query-side blocks train with AdamW (lr 1e-5, weight decay
0.01) next to the student's own Adam groups. Lower layers run once and
are cached in fp16 in host RAM. N = 0 is the frozen control in the same
PyTorch code; [`check_unfreeze_parity.py`](check_unfreeze_parity.py)
shows its student matches `model.py` to ~1e-15 (logits, KL, penalty,
gradients, one Adam step), and on the real data it is level with the
JAX frozen e5 run above (+0.42 hit@10, −0.11 to +0.94). Split seed 2,
64 heads, k = 12, seeds 1–3, 100 epochs, batch 256, GTX 1660 SUPER.

Every column is at each run's best held-out hit@10 epoch (one
checkpoint rule throughout):

| Query blocks trained | Test hit@1 | Test hit@10 | Test hit@50 | Test KL | Epochs chosen | Time per seed | Peak allocated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (frozen) | 0.427 | 0.796 (0.790–0.803) | 0.914 | 1.204 | 86, 71, 78 | 0.8 min | 0.17 GiB |
| 1 | 0.558 | 0.840 (0.838–0.842) | 0.914 | 1.020 | 34, 39, 48 | 35 min | 1.87 GiB |
| 2 | 0.599 | 0.852 (0.851–0.853) | 0.914 | 0.854 | 97, 96, 94 | 74 min | 3.26 GiB |

Peak allocated is `torch.cuda.max_memory_allocated()` per seed, reset
after the query cache is built; it is not total VRAM use. Under other
checkpoint rules, reported separately: at the best held-out hit@50
epoch, test hit@50 is 0.911 / 0.917 / 0.916; at the best held-out KL
epoch, held-out KL is 1.180 / 0.912 / 0.816 and test KL 1.185 / 0.936 /
0.851.

Paired with `compare_ranks.py --select hit10` (2,129 test items, seeds
averaged per item, item bootstrap):

| Pair | hit@10 | hit@50 |
| --- | --- | --- |
| 1 block − frozen | +4.45 (+3.29 to +5.59) | +0.00 (−0.83 to +0.85) |
| 2 blocks − frozen | +5.64 (+4.23 to +7.00) | −0.06 (−1.00 to +0.94) |
| 2 blocks − 1 block | +1.19 (+0.28 to +2.07) | −0.06 (−0.80 to +0.70) |

Items entering and leaving each list, per seed (1, 2, 3), same epochs:

| Pair | Top 10: enter / leave | Top 50: enter / leave |
| --- | --- | --- |
| 1 block vs frozen | 157, 170, 178 / 75, 79, 67 | 58, 58, 56 / 52, 59, 61 |
| 2 blocks vs frozen | 198, 208, 212 / 90, 89, 79 | 81, 72, 71 / 78, 74, 76 |
| 2 blocks vs 1 block | 85, 89, 78 / 59, 61, 56 | 52, 44, 43 / 55, 45, 43 |

- **Every seed agrees** on both hit@10 gains (per seed +3.9 to +5.2 for
  one block, +5.1 to +6.3 for two).
- **The top 50 changes membership without a net gain.** About 55–80
  items enter it and about as many leave, so the trained query side does
  reach different folders; it just loses as many as it gains at 50.
  This does not show where the remaining misses come from.
- **Two blocks may not be finished.** Their best hit@10 epochs were
  94–97 of 100, and held-out KL was still falling; one block peaked at
  epochs 34–48. Longer two-block training is untested.
- **Memory.** The first two-block run stalled at seed 2, epoch 66, with
  the 6 GB card nearly full. The committed two-block results are a full
  rerun of the unchanged script through a launcher that calls
  `torch.cuda.empty_cache()` after each batch; the 166 epochs both runs
  logged have identical held-out metrics. Three blocks were not tried.
- **Fixture checks in these runs:** the run-time check compared the
  cached query path with the fixture's vectors on the first 256 queries
  only (cosine 1.000000), and the results copy the fixture's text
  digest. The trainer now rebuilds every ordered folder and query ID,
  the tree arrays and the text digest from WordNet and refuses a
  fixture that differs, and checks the cached path on every query
  (`--check-only` runs just these checks). The rebuilt digest is
  cfb2673a…, the one every fixture in this README records. Re-checking
  the e5 fixture used here needs the PC, where it was built.

#### Absorption and size-prior targets (check, no training)

Before swapping the teacher, [`target_check.py`](target_check.py)
([`results_target_check.json`](results_target_check.json)) asked where
each candidate soft target puts the true folder for the same 2,129 test
items. The absorption readout is g(L + G)⁻¹e_s on the folder tree, edge
conductance form^(−1) (α = 2), uniform leak λ.

- **Hop and plain absorption put the true folder first for every item,**
  at every leak tried (0.03, 0.1, 0.3, 1, 3). For absorption this follows
  from the uniform-leak setup itself, so it says the target is usable,
  not that a student would gain from it.
- **Absorption is a much sharper target:** at λ = 3 (the re-ranker
  setting) it puts 72% of its mass on the true folder on average,
  against 14% for the hop teacher at τ = 1.
- **The size priors only matter at soft leaks.** At λ = 3,
  degree^0.25 never moves the true folder off the top, and
  (1 + items)^0.25 moves it for 1 item. At λ = 0.03 / 0.1 / 0.3 the
  degree prior puts another folder first for 472 / 278 / 80 items
  (top-1 0.778 / 0.869 / 0.962), and the item prior for 427 / 269 / 143.
  The winner is one hop away (median) with 2–3× the true folder's
  degree and 1.5–3× its item count. The true folder never leaves the top 10.
- **Not yet run:** the student trained on the absorption target (with or
  without a prior). The unfreezing runs above all use the hop teacher.
  dot's plan for it: frozen PyTorch control, hop against plain
  absorption at λ = 3, the size prior as a separate arm, and a hop
  control whose teacher temperature is fitted on training rows to match
  absorption's mean true-folder mass (student temperature fixed); one
  block only if frozen absorption wins on held-out hit@10.

#### Absorption as the training target: plan, written before the runs

dot's plan (Dec 20), on the frozen e5 student so only the teacher
changes. Same split seed 2, 64 heads, k = 12, seeds 1–3, 100 epochs,
student temperature 1, epoch chosen on held-out hit@10, e5 fixture
rebuilt on the PC and checked with `unfreeze_e5.py --check-only`
(every ordered ID, the tree arrays, the text digest, and the cached
one-block path against every query vector). Five arms:

| Arm | Teacher | Mean training mass on the true folder |
| --- | --- | --- |
| hop | softmax(−hops / 1), as before | 0.14 |
| hop, matched | softmax(−hops / 0.380), temperature fitted on training rows | 0.723 |
| absorption | λ (L + λI)⁻¹ e_s, λ = 3, α = 2 | 0.723 |
| absorption × degree^0.25 | renormalized | 0.744 |
| absorption × (1 + items)^0.25 | training items only, renormalized | 0.759 |

Decision rule, fixed now: absorption counts as better if its paired
test hit@10 over the matched hop arm (`compare_ranks.py --select
hit10`) has a 95% interval above zero; the prior arms are judged the
same way against plain absorption. Only if frozen absorption wins does
it get a one-block run. KL is not compared across teachers.

#### Absorption as the training target: results

**Absorption does not beat a hop teacher of the same sharpness: test
hit@10 +0.17 over the matched hop arm (95% −0.61 to +1.00), so by the
rule above it gets no one-block run. Both beat the original hop teacher
by about 6.6 points of hit@10 and 3.1 of hit@50, and the matched-hop
control recovered nearly all of absorption's gain.**

Fixture rebuilt on the PC: text digest cfb2673a…, and `--check-only`
passed on all 21,283 queries (minimum cosine 0.9999998; the check ran
through a launcher that calls `torch.cuda.empty_cache()` after each
encoder pass, because without it the 6 GB card filled). The hop arm
reruns the frozen control above: its held-out curve differs from the
committed one by at most 0.75 points of hit@10 (GPU nondeterminism).

All columns at each run's best held-out hit@10 epoch:

| Arm | Teacher mass on true folder (train) | Test hit@1 | Test hit@10 | Test hit@50 | Epochs chosen |
| --- | --- | --- | --- | --- | --- |
| hop (τ 1) | 0.137 | 0.427 | 0.797 (0.789–0.806) | 0.914 | 86, 62, 58 |
| hop, matched (τ 0.380) | 0.723 | 0.511 | 0.862 (0.860–0.864) | 0.945 | 48, 51, 71 |
| absorption, λ = 3 | 0.723 | 0.493 | 0.864 (0.860–0.869) | 0.946 | 38, 37, 40 |
| absorption × degree^0.25 | 0.744 | 0.491 | 0.868 (0.862–0.873) | 0.949 | 29, 37, 40 |
| absorption × (1 + items)^0.25 | 0.759 | 0.492 | 0.863 (0.861–0.864) | 0.948 | 32, 42, 40 |

Paired, `compare_ranks.py --select hit10`:

| Pair | hit@10 | hit@50 |
| --- | --- | --- |
| absorption − matched hop | +0.17 (−0.61 to +1.00) | +0.03 (−0.52 to +0.55) |
| absorption − hop | +6.70 (+5.39 to +7.86) | +3.15 (+2.29 to +4.06) |
| matched hop − hop | +6.53 (+5.40 to +7.67) | +3.12 (+2.25 to +3.98) |
| × degree − absorption | +0.44 (+0.00 to +0.88) | +0.31 (+0.02 to +0.61) |
| × items − absorption | −0.11 (−0.55 to +0.31) | +0.25 (−0.02 to +0.53) |
| × degree − matched hop | +0.61 (−0.17 to +1.44) | +0.34 (−0.22 to +0.88) |
| matched hop (frozen) − 2 trained blocks (hop τ 1) | +0.97 (−0.38 to +2.25) | +3.16 (+2.14 to +4.16) |

- **The matched-hop control recovered nearly all of the gain,** at
  hit@10 and at hit@50, so a sharper hop teacher does about as well as
  absorption here; this does not separate sharpness from every other
  difference between the two teachers.
- **The degree prior is a hint, not a pass:** its interval over plain
  absorption starts at zero (every seed slightly positive), and it is
  level with the matched hop arm. The item prior does nothing at hit@10.
- **Sharper teacher and trained blocks act differently.** Frozen e5 with
  the matched hop teacher is level with two trained blocks at hit@10
  (+0.97, −0.38 to +2.25), 3.2 points ahead at hit@50, and well behind
  at hit@1 (0.511 against 0.599). Whether the two add up is untested.
- **Teacher temperature was fitted to one target mass only;** other
  temperatures were not swept, and KL is not compared across teachers.

#### One trained block with the sharper teachers

**On split 2, both changes improve hit@10, and together they do best:
one trained query block with the matched hop teacher (τ 0.380) reaches
test hit@10 0.898, +5.73 over one block with
the hop teacher at τ 1 and +3.57 over the frozen student with the same
teacher. It also beats two trained blocks at τ 1 on every list size
measured: hit@1 +4.45, hit@10 +4.54, hit@120 +2.44.** Absorption with
one block is level at hit@10 (−0.19, −0.83 to +0.44) but 3.05 points
behind at hit@1 (−4.18 to −1.89).

dot's plan (Dec 20): fill the missing cell of frozen / one block ×
τ 1 / τ 0.380. Same setup as the one-block run above (split seed 2,
seeds 1–3, 100 epochs, AdamW 1e-5 on the top block), fixture rebuilt
and checked on all 21,283 queries (minimum cosine 0.9999998). Both runs
used a launcher that calls `torch.cuda.empty_cache()` after each
encoder pass and optimizer step; the script was unchanged. The
absorption run was added at John's request (Dec 20), to compare speed
as well as ranking.

All columns at each run's best held-out hit@10 epoch:

| Run | Test hit@1 | Test hit@10 | Test hit@50 | Test hit@120 | Epochs chosen | First epoch within 0.5 points of best |
| --- | --- | --- | --- | --- | --- | --- |
| frozen, hop τ 1 | 0.427 | 0.796 | 0.914 | 0.956 | 86, 71, 78 | — |
| 1 block, hop τ 1 | 0.558 | 0.840 | 0.914 | 0.947 | 34, 39, 48 | 30, 36, 40 |
| 2 blocks, hop τ 1 | 0.599 | 0.852 | 0.914 | 0.946 | 97, 96, 94 | — |
| frozen, matched hop | 0.511 | 0.862 | 0.945 | 0.971 | 48, 51, 71 | 32, 38, 25 |
| 1 block, matched hop | 0.643 | 0.898 (0.893–0.901) | 0.953 | 0.971 | 44, 50, 37 | 30, 24, 27 |
| 1 block, absorption | 0.613 | 0.896 (0.892–0.900) | 0.954 | 0.973 | 48, 36, 34 | 25, 22, 22 |

Paired, `compare_ranks.py --select hit10` for hit@10 and hit@50; hit@1
and hit@120 with the same item bootstrap:

| Pair | hit@1 | hit@10 | hit@50 | hit@120 |
| --- | --- | --- | --- | --- |
| 1 block matched hop − frozen matched hop | +13.26 (+11.70 to +14.84) | +3.57 (+2.66 to +4.45) | +0.77 (+0.13 to +1.41) | +0.00 (−0.47 to +0.44) |
| 1 block: matched hop − hop τ 1 | | +5.73 (+4.70 to +6.80) | +3.87 (+3.04 to +4.74) | |
| 1 block matched hop − 2 blocks hop τ 1 | +4.45 (+2.80 to +5.93) | +4.54 (+3.44 to +5.65) | +3.93 (+2.99 to +4.85) | +2.44 (+1.64 to +3.21) |
| 1 block: absorption − matched hop | −3.05 (−4.18 to −1.89) | −0.19 (−0.83 to +0.44) | +0.09 (−0.47 to +0.66) | +0.20 (−0.27 to +0.64) |
| absorption: 1 block − frozen | | +3.21 (+2.29 to +4.09) | +0.83 (+0.23 to +1.42) | |

- **The trained block buys mostly the head:** with the matched hop
  teacher, one block adds 13 points at hit@1 and nothing at hit@120. The
  sharper teacher buys the long list.
- **Absorption came within 0.5 points of its own best held-out hit@10
  at epochs 22–25, against 24–30 for matched hop.** That is not a shown
  time-to-quality win: per-epoch cost is the same (about 23 s on this
  card), each full 100-epoch seed took 39–42 minutes with either
  teacher, and absorption gives up 3 points of hit@1.
- **This is one split and one temperature.** The matched temperature
  was fitted to one target mass; other temperatures were not swept. A
  new default should be confirmed on a fresh split (dot).

#### Confirmation on split seed 3: plan, written before the runs

dot's rule (Dec 20): confirm one trained block with the sharper hop
teacher on rows not previously used for validation or test (they may
have been training items in earlier runs), with every setting
fixed before any test rank is read. Split seed 3 has not been used by
any run in this folder. Its test and held-out items are drawn with
`--disjoint-test-from 1 2`, so none of them was in a held-out or test
set of split 0, 1 or 2 (2,129 test, 2,128 held-out, 17,026 training
items). Fixed: e5-base-v2 at f52bf8ec…, 64 heads, k = 12, seeds 1–3,
100 epochs, student τ 1, the hop teacher at τ 0.380 (`--teacher-tau
0.38`, the value fitted on split 2, not refitted), AdamW 1e-5 on the top
query block, checkpoint by held-out hit@10. Three arms on identical
rows: frozen with hop τ 1, frozen with hop τ 0.380, and one trained
block with hop τ 0.380.

Decision rule: the one-block result is confirmed if its paired test
hit@10 over frozen τ 0.380 has a 95% interval above zero
(`compare_ranks.py --select hit10`); the sharper teacher is confirmed if
frozen τ 0.380 over frozen τ 1 does too. Paired hit@1, @50 and @120 are
reported from the same checkpoints.

#### Confirmation on split seed 3: results

**Both results are confirmed on rows not previously used for
validation or test. One
trained block over the frozen student, both with the hop teacher at
τ 0.380: test hit@10 +3.24 (95% +2.33 to +4.09). The sharper teacher
over τ 1, both frozen: +7.69 (+6.50 to +8.88).** Every seed agrees, and
both intervals clear the rule written above. On split 2 the same pairs
gave +3.57 and +6.53.

Split seed 3 with `--disjoint-test-from 1 2`: 2,129 test and 2,128
held-out items, none of them in a held-out or test set of split 0, 1 or
2 (checked after the run). Fixture rebuilt on the PC (digest
cfb2673a…); the trained arm's cache check passed on all 21,283 queries
(minimum cosine 0.9999998); the τ 0.380 teacher puts 0.723 of its
training mass on the true folder, as on split 2. Only the trained arm
used the memory-release launcher.

All columns at each run's best held-out hit@10 epoch:

| Arm | Test hit@1 | Test hit@10 | Test hit@50 | Test hit@120 | Epochs chosen |
| --- | --- | --- | --- | --- | --- |
| frozen, hop τ 1 | 0.402 | 0.801 (0.797–0.804) | 0.920 | 0.955 | 90, 86, 46 |
| frozen, hop τ 0.380 | 0.496 | 0.878 (0.876–0.880) | 0.951 | 0.972 | 46, 38, 49 |
| 1 block, hop τ 0.380 | 0.641 | 0.911 (0.909–0.912) | 0.961 | 0.977 | 35, 57, 37 |

Paired (hit@10 and hit@50 from `compare_ranks.py --select hit10`;
hit@1 and hit@120 with the same item bootstrap):

| Pair | hit@1 | hit@10 | hit@50 | hit@120 |
| --- | --- | --- | --- | --- |
| 1 block − frozen (τ 0.380) | +14.50 (+12.96 to +16.08) | +3.24 (+2.33 to +4.09) | +1.06 (+0.55 to +1.60) | +0.49 (+0.05 to +0.96) |
| frozen τ 0.380 − frozen τ 1 | +9.39 (+7.89 to +10.82) | +7.69 (+6.50 to +8.88) | +3.12 (+2.35 to +3.85) | +1.78 (+1.17 to +2.43) |
| 1 block τ 0.380 − frozen τ 1 | +23.89 (+22.19 to +25.57) | +10.93 (+9.66 to +12.21) | +4.18 (+3.35 to +5.01) | +2.27 (+1.63 to +2.93) |

- **The pattern from split 2 holds:** the trained block mostly lifts the
  head (hit@1 +14.5), the sharper teacher lifts the whole list.
- **Shortlist size for 90% recall** (smallest N whose test recall,
  averaged over seeds, reaches 0.90; item bootstrap in brackets): one
  block τ 0.380 needs 8 (7–11), frozen τ 0.380 15 (12–19), frozen τ 1
  35 (30–43). The one-block arm's hit@10 of 0.911 has an item-bootstrap
  lower bound of 0.8995, so ten slots do not certainly reach 90%. The
  hit@10 ranges in the table above are across seeds, not intervals.
- **Default (dot, Dec 20):** one trained e5-base query block with the
  hop teacher at τ 0.380 and checkpoint selection by held-out hit@10
  becomes the WordNet student's default; frozen τ 0.380 is the cheaper
  fallback. This confirms the fixed setting, not that 0.380 is optimal
  or that it carries over to Pearltrees.
- **Still one temperature.** τ 0.380 was fitted on split 2 and locked
  here; no temperature sweep was run.
- **Split check:** [`test_split_disjoint.py`](test_split_disjoint.py)
  checks the split's sizes, that it partitions every item, that it is
  deterministic, that no held-out or test item was in a held-out or
  test set of split 0, 1 or 2, that the committed ranks use it, and that
  `split_indices` is unchanged.

Commands (run from this folder; the trained arm ran through a launcher
outside the repo that calls `torch.cuda.empty_cache()` after each
encoder pass and optimizer step, with the script unchanged):

```
python3 build_data_encoders.py --wordnet-noun data.noun --encoder e5 \
    --revision f52bf8ec8c7124536f0efb74aca902b2995e5bcd --device cuda --out e5.npz
C="--data e5.npz --wordnet-noun data.noun --split-seed 3 --disjoint-test-from 1 2 \
   --seeds 1 2 3 --epochs 100 --device cuda"
python3 unfreeze_e5.py $C --trainable-blocks 0 \
    --out results_split3_e5_frozen_tau1.json --save-ranks ranks_split3_e5_frozen_tau1.npz
python3 unfreeze_e5.py $C --trainable-blocks 0 --teacher-tau 0.38 \
    --out results_split3_e5_frozen_tau038.json --save-ranks ranks_split3_e5_frozen_tau038.npz
python3 unfreeze_e5.py $C --trainable-blocks 1 --teacher-tau 0.38 \
    --out results_split3_e5_b1_tau038.json --save-ranks ranks_split3_e5_b1_tau038.npz
python3 compare_ranks.py ranks_split3_e5_b1_tau038.npz ranks_split3_e5_frozen_tau038.npz --select hit10
python3 compare_ranks.py ranks_split3_e5_frozen_tau038.npz ranks_split3_e5_frozen_tau1.npz --select hit10
python3 test_split_disjoint.py
```

#### Folder titles plus definitions: plan, written before the runs

dot's next test (Dec 20): does richer folder text help the new default?
Every fixture so far embeds a folder as its lemmas only ("dog, domestic
dog, Canis familiaris"). `build_data_encoders.py --folder-text
title_def` adds ": " and the folder's own WordNet definition, the same
form query text already has; nothing from any other entry (no child or
held-out text) goes in. The text digest changes to ce187fcbba33…;
`unfreeze_e5.py --folder-text title_def` rebuilds and checks it. Median
folder text is 13 words (66 at most). For 133 of the 21,283 items
(0.6%), a lemma of the item appears in its true folder's definition (6
for a random folder); that is the folder's own entry and is kept.

Fixed: split seed 3 with `--disjoint-test-from 1 2` (the rows of the
confirmation above), e5-base-v2 at f52bf8ec…, 64 heads, k = 12, seeds
1–3, 100 epochs, hop teacher τ 0.380, checkpoint by held-out hit@10.
New arms, both with title_def folder vectors: frozen, and one trained
query block. The title-only arms are the confirmation's committed runs
on the same rows.

Decision rule: definitions help the default if one block with title_def
over one block with titles has a paired test hit@10 95% interval above
zero (`compare_ranks.py --select hit10`). The frozen pair and hit@1,
@50, @120 are reported from the same checkpoints.

#### Folder titles plus definitions: results

**Definitions help the default. One trained block with title_def
folders over one trained block with titles: test hit@10 +2.13 (95%
+1.33 to +2.88), on the same 2,129 test items, so the interval clears
the rule written above.** Every seed agrees (+2.02, +1.97, +2.40). For
the frozen student the hit@10 gain is +0.86 (−0.14 to +1.93), not
shown, though its hit@50 gain is (+1.74, +1.03 to +2.47).

Fixture built on the PC with `--folder-text title_def` (digest
ce187fcbba33…, `data.noun` matching the earlier fixtures); 0 of 6,174
folders and 0 of 21,283 queries were cut at 256 tokens. The trained
arm's cache check passed on all 21,283 queries (minimum cosine
0.9999998); the τ 0.380 teacher puts 0.723 of its training mass on the
true folder, as before. Only the trained arm used the memory-release
launcher. The test items are identical to the split 3 runs' (checked
from the saved ranks).

All columns at each run's best held-out hit@10 epoch; the title-only
rows are the split 3 confirmation's:

| Arm | Test hit@1 | Test hit@10 | Test hit@50 | Test hit@120 | Epochs chosen |
| --- | --- | --- | --- | --- | --- |
| frozen, titles | 0.496 | 0.878 (0.876–0.880) | 0.951 | 0.972 | 46, 38, 49 |
| frozen, titles + definitions | 0.509 | 0.887 (0.884–0.890) | 0.968 | 0.987 | 46, 33, 58 |
| 1 block, titles | 0.641 | 0.911 (0.909–0.912) | 0.961 | 0.977 | 35, 57, 37 |
| 1 block, titles + definitions | 0.669 | 0.932 (0.929–0.935) | 0.973 | 0.987 | 49, 40, 34 |

Paired (hit@10 and hit@50 from `compare_ranks.py --select hit10`;
hit@1 and hit@120 with the same item bootstrap):

| Pair | hit@1 | hit@10 | hit@50 | hit@120 |
| --- | --- | --- | --- | --- |
| 1 block: definitions − titles | +2.85 (+1.33 to +4.28) | +2.13 (+1.33 to +2.88) | +1.17 (+0.63 to +1.77) | +0.94 (+0.49 to +1.39) |
| frozen: definitions − titles | +1.36 (−0.28 to +2.99) | +0.86 (−0.14 to +1.93) | +1.74 (+1.03 to +2.47) | +1.50 (+1.02 to +2.02) |
| definitions: 1 block − frozen | +15.99 (+14.40 to +17.60) | +4.51 (+3.59 to +5.45) | +0.50 (+0.00 to +0.99) | −0.08 (−0.42 to +0.25) |

- **The combination performed best at hit@10 on split 3.** With
  definitions, the trained student is ahead at every list size
  reported; the trained block still lifts the head most (hit@1 +16).
  With definitions the trained block no longer adds anything at 120
  folders. No interaction between the two changes was tested.
- **Shortlist size for 90% recall** (as above, item bootstrap in
  brackets): one block with definitions needs 5 (4–7), against 8
  (7–11) with titles; frozen with definitions 12 (11–14), against 15.
  Five is the point estimate. The one-block hit@10 of 0.932 has an
  item-bootstrap lower bound of 0.922, so ten slots (not five) reach
  90% on these items.
- **Recipe (dot, Dec 21):** `title_def` joins the recommended trained
  WordNet recipe: e5-base, one trained query block, hop teacher at
  τ 0.380, checkpoint by held-out hit@10, folder text with definitions.
  The command-line default stays `title`, so existing fixtures still
  work, and the frozen and Pearltrees defaults do not change on this
  evidence.
- **Not explained by items named in their folder's definition.** 7 of
  the 2,129 test items (76 of 21,283 in all) have one of their lemmas,
  as a whole word or phrase, in their true folder's definition. This is
  a stricter match than the plan's count of 133. Without those 7 the
  one-block gain is +2.12 (+1.35 to +2.92).
- **What this does not show:** that WordNet-style definitions exist for
  Pearltrees folders, or which other folder text (child titles, item
  titles) would do as well. The temperature is still the fixed 0.380.

Commands (run from this folder; same launcher note as above):

```
python3 build_data_encoders.py --wordnet-noun data.noun --encoder e5 --folder-text title_def \
    --revision f52bf8ec8c7124536f0efb74aca902b2995e5bcd --device cuda --out e5_def.npz
C="--data e5_def.npz --folder-text title_def --wordnet-noun data.noun --split-seed 3 \
   --disjoint-test-from 1 2 --seeds 1 2 3 --epochs 100 --device cuda --teacher-tau 0.38"
python3 unfreeze_e5.py $C --trainable-blocks 0 \
    --out results_defs_e5_frozen_def.json --save-ranks ranks_defs_e5_frozen_def.npz
python3 unfreeze_e5.py $C --trainable-blocks 1 \
    --out results_defs_e5_b1_def.json --save-ranks ranks_defs_e5_b1_def.npz
python3 compare_ranks.py ranks_defs_e5_b1_def.npz ranks_split3_e5_b1_tau038.npz --select hit10
python3 compare_ranks.py ranks_defs_e5_frozen_def.npz ranks_split3_e5_frozen_tau038.npz --select hit10
```

#### Definitions on only some folders: plan, written before the runs

John (Dec 22): Pearltrees folders only sometimes have an editorial, so a
gain from every WordNet folder having its definition need not carry
over. This test gives definitions to a share of folders only.

- **Share:** p is the share of folders in John's Dec 19 Pearltrees
  export with a non-empty editorial, counted on the PC (counts only, no
  text leaves the machine), rounded to two decimals. It is fixed before
  any WordNet run.
- **Which folders:** `build_data_encoders.py --folder-text title_def
  --def-fraction p --def-seed 0` gives round(p × 6,174) folders, drawn
  uniformly, their definition; the rest keep lemmas only. The fixture
  saves the mask (`has_def`), and `unfreeze_e5.py --def-fraction p
  --def-seed 0` rebuilds and checks the digest. With the default
  fraction 1 the title_def digest is unchanged (ce187fcbba33…), and
  fraction 0 gives the title digest (cfb2673a…).
- **Fixed:** everything as in the two sections above (split seed 3 with
  `--disjoint-test-from 1 2`, e5-base-v2 at f52bf8ec…, 64 heads, k = 12,
  seeds 1–3, 100 epochs, hop teacher τ 0.380, checkpoint by held-out
  hit@10). One arm: one trained query block on the mixed fixture.
- **Decision rule:** partial definitions still help if the mixed arm
  over the title-only one-block arm has a paired test hit@10 95%
  interval above zero (`compare_ranks.py --select hit10`). Also
  reported: mixed against all-definitions, hit@1/@50/@120, and the gain
  split by whether an item's true folder got a definition.
- **Limit, known in advance:** Pearltrees editorials are probably not
  spread at random (larger or older folders may have them more often),
  and an editorial is not a WordNet gloss. This tests partial coverage
  of the same kind of text, not Pearltrees itself.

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

## Routing temperature: retrained

64 heads, three seeds, the same split and settings as the k sweep, with
the routing temperature fixed at each value during training. k = 64
uses every head for every item. The 0.1 rows are the default; the
k = 16 one is the k-sweep row. Test split, mean of three seeds.

| k | Routing temperature | Held-out KL | Test KL | Held-out top-1 | Held-out hops | Mixing weight | hit@1 | hit@10 | hit@50 | hit@100 | List size for reliable 90% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| – | frozen baseline | 2.217 | 2.239 | 0.331 | 3.68 | – | 34.3 | 69.6 | 83.4 | 87.5 | 176 |
| 16 | 0.01 | 1.556 | 1.586 | 0.348 | 2.95 | 5.2 | 34.7 | 69.0 | 83.9 | 88.9 | 146 |
| 16 | 0.03 | 1.506 | 1.506 | 0.328 | 2.84 | 6.8 | 33.0 | 69.0 | 84.8 | 89.5 | 134 |
| 16 | 0.1 | 1.469 | 1.470 | 0.333 | 2.78 | 19 | 33.9 | 70.9 | 85.4 | 89.9 | 122 |
| 16 | 0.3 | 1.595 | 1.609 | 0.341 | 2.96 | 14.4 | 34.5 | 71.6 | 86.5 | 91.0 | 105 |
| 16 | 1.0 | 1.650 | 1.661 | 0.348 | 2.89 | 10.9 | 35.4 | 72.0 | 86.1 | 90.7 | 108 |
| 16 | learned | 1.572 | 1.571 | 0.329 | 2.88 | 3.1 | 33.8 | 69.5 | 84.5 | 89.5 | 131 |
| 64 | 0.01 | 1.558 | 1.585 | 0.349 | 2.95 | 5.6 | 34.7 | 68.9 | 83.9 | 88.5 | 151 |
| 64 | 0.03 | 1.504 | 1.505 | 0.323 | 2.85 | 9.0 | 32.4 | 68.6 | 84.3 | 89.4 | 134 |
| 64 | 0.1 | 1.464 | 1.460 | 0.321 | 2.77 | 43.4 | 33.0 | 69.4 | 85.1 | 89.7 | 132 |
| 64 | 0.3 | 1.553 | 1.568 | 0.364 | 2.76 | −61.7 | 36.1 | 72.4 | 86.7 | 90.5 | 115 |
| 64 | 1.0 | 1.650 | 1.668 | 0.367 | 2.83 | −93.4 | 36.7 | 72.7 | 86.8 | 90.8 | 106 |
| 64 | learned | 1.569 | 1.567 | 0.330 | 2.90 | 3.0 | 33.6 | 69.7 | 84.9 | 89.9 | 125 |

The first page (list size for 50%) is 3 folders in every row.

Choosing on the held-out split:

- By held-out KL the best temperature is 0.1 at both k.
- By held-out hit@50 and hit@120 it is 0.3 or 1.0 at both k (held-out
  hit@50 0.849 and 0.851 at k = 16, 0.854 and 0.856 at k = 64, against
  0.832 or 0.833 at 0.1).

Paired differences on the test split against 0.1 at the same k, in
points of hit rate with 95% intervals over items:

| k | Temperature | hit@50 minus 0.1 | hit@120 minus 0.1 |
| --- | --- | --- | --- |
| 16 | 0.01 | −1.5 [−2.5, −0.5] | −1.1 [−1.9, −0.3] |
| 16 | 0.03 | −0.6 [−1.4, +0.1] | −0.5 [−1.2, +0.1] |
| 16 | 0.3 | +1.0 [+0.2, +1.9] | +0.8 [+0.1, +1.5] |
| 16 | 1.0 | +0.7 [−0.2, +1.7] | +0.7 [−0.1, +1.5] |
| 16 | learned | −0.9 [−1.8, +0.1] | −0.4 [−1.2, +0.4] |
| 64 | 0.01 | −1.2 [−2.3, −0.1] | −0.8 [−1.7, +0.2] |
| 64 | 0.03 | −0.8 [−1.7, +0.0] | +0.0 [−0.7, +0.7] |
| 64 | 0.3 | +1.6 [+0.8, +2.5] | +0.9 [+0.2, +1.7] |
| 64 | 1.0 | +1.6 [+0.7, +2.7] | +1.3 [+0.5, +2.2] |
| 64 | learned | −0.2 [−1.2, +0.8] | +0.4 [−0.5, +1.3] |

What this shows:

- **Temperature does not trace the k trade-off.** In the k sweep KL and
  top-1 fell together as k rose. Here KL is lowest at 0.1 and rises on
  both sides, and top-1 is higher at both the sharp and the flat end.
  Only the flat end (0.3, 1.0) also helps recall at 50 and beyond.
- **KL and recall choose different temperatures.** The gain at 0.3 to
  1.0 is 1 to 1.6 points of hit@50 and about 20 folders off the
  reliable-90% list.
- **At k = 64 and temperature 0.3 or 1.0 the mixing weight is strongly
  negative.** With near-equal weights over all 64 heads the layer adds
  almost the same vector to every query, and training learns to
  subtract it. The best-recall rows are closer to removing a common
  direction from the query than to routing.
- k and temperature were changed together in the k sweep (temperature
  fixed at 0.1), so that sweep could not separate them. These rows do.

### Learned temperature

The routing temperature trained as its log, starting at 0.1, clipped to
0.01 to 1.0, with the scalar learning rate.

| k | Seed | Best held-out epoch | Temperature at that epoch | After epoch 1 / 2 / 4 / 9 / 19 / 49 / 99 |
| --- | --- | --- | --- | --- |
| 16 | 1 | 31 | 0.0101 | 0.039 / 0.052 / 0.061 / 0.037 / 0.015 / 0.010 / 0.010 |
| 16 | 2 | 22 | 0.0152 | 0.041 / 0.056 / 0.063 / 0.038 / 0.018 / 0.010 / 0.010 |
| 16 | 3 | 20 | 0.0188 | 0.039 / 0.053 / 0.063 / 0.041 / 0.018 / 0.010 / 0.010 |
| 64 | 1 | 24 | 0.0129 | 0.035 / 0.050 / 0.063 / 0.039 / 0.017 / 0.010 / 0.010 |
| 64 | 2 | 22 | 0.0166 | 0.038 / 0.052 / 0.063 / 0.040 / 0.019 / 0.010 / 0.010 |
| 64 | 3 | 20 | 0.0199 | 0.036 / 0.050 / 0.065 / 0.042 / 0.019 / 0.010 / 0.010 |

- **Every run reaches the lower bound, 0.01**, by epoch 49. The
  best held-out epoch comes earlier (20 to 31), with the temperature at
  0.010 to 0.020. Seed 1 at k = 16 is at the bound there.
- **It is worse than the fixed 0.1 on KL** (test 1.57 against 1.47 and
  1.46) and no better on recall. It lands near the fixed 0.03 rows.
- **It does not find the high temperatures that help recall.** The
  temperature is trained on teacher KL on the training split, which
  rewards sharper routing there. So it is not a way to choose the
  temperature for shortlist reliability. The measured 90% list size is.

Head use at each model's learned temperature, test items
(`temperature_diagnostic.py --learned`):

| k | Seed | Temperature | Effective heads, percentiles 10 / 25 / 50 / 75 / 90 | Items using at most 2 heads | Median effective heads from the lowest-gap quarter to the top tenth |
| --- | --- | --- | --- | --- | --- |
| 16 | 1 | 0.0101 | 1.0 / 1.0 / 1.2 / 1.8 / 2.6 | 79% | 2.4 / 1.4 / 1.1 / 1.0 / 1.0 |
| 16 | 2 | 0.0152 | 1.0 / 1.1 / 1.5 / 2.3 / 3.6 | 66% | 3.0 / 1.9 / 1.3 / 1.1 / 1.0 |
| 16 | 3 | 0.0188 | 1.0 / 1.2 / 1.8 / 2.8 / 4.3 | 55% | 3.4 / 2.5 / 1.5 / 1.1 / 1.0 |
| 64 | 1 | 0.0129 | 1.0 / 1.0 / 1.3 / 2.1 / 3.1 | 72% | 2.7 / 1.7 / 1.1 / 1.0 / 1.0 |
| 64 | 2 | 0.0166 | 1.0 / 1.1 / 1.6 / 2.6 / 4.0 | 61% | 3.2 / 2.1 / 1.3 / 1.1 / 1.0 |
| 64 | 3 | 0.0199 | 1.0 / 1.3 / 2.0 / 3.1 / 4.6 | 51% | 3.6 / 2.7 / 1.6 / 1.1 / 1.0 |

The gap is the best head's cosine minus the second best's. Its median
is 0.038 in these models and 11 to 12% of items have a gap of at least
0.1. Items with a clear best head use one head, and items with close
heads use two to four. No item uses 12 or more.

## Top-N margin loss

The loss for one item is `max(0, margin + s_N − s_true)`, with `s_N`
the N-th highest score among the other folders and margin 1 in logit
units. It is zero once the true folder is inside the first N by the
margin. 64 heads, k = 12, routing temperature 0.1, the same seeds and
split. "Margin only" drops the KL term; "KL + margin" adds the two with
weight 1 each. The control is the KL-only setting retrained in the same
batch of runs.

Each run saves four epochs: the one with the best held-out value of its
own training objective, and the ones with the best held-out hit@10,
hit@50 and hit@120. Test split, mean of three seeds, epoch chosen by
the training objective:

| Loss | Test KL | hit@1 | hit@10 | hit@50 | hit@100 | List size for reliable 90% | Measured list size at 90% | First page (50%) | Mixing weight |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen baseline | 2.239 | 34.3 | 69.6 | 83.4 | 87.5 | 176 | 146 [121, 176] | 3 | – |
| KL only (control) | 1.475 | 33.9 | 70.5 | 85.5 | 89.7 | 128 | 106 [86, 128] | 3 | 16.0 |
| margin at 10 only | 2.289 | 43.0 | 82.0 | 91.7 | 93.9 | 45 | 37 [29, 45] | 2 | −1.6 |
| margin at 50 only | 2.271 | 40.7 | 80.8 | 92.0 | 94.6 | 41 | 32 [26, 41] | 2 | −1.3 |
| margin at 120 only | 2.260 | 38.7 | 79.3 | 91.5 | 94.6 | 47 | 39 [30, 47] | 2 | −1.4 |
| KL + margin at 10 | 1.638 | 43.1 | 81.3 | 91.5 | 94.1 | 47 | 37 [30, 47] | 2 | −8.3 |
| KL + margin at 50 | 1.586 | 38.6 | 77.8 | 91.2 | 94.2 | 50 | 42 [34, 50] | 2 | −9.5 |
| KL + margin at 120 | 1.551 | 37.3 | 76.2 | 90.0 | 93.8 | 59 | 51 [43, 59] | 2 | −10.6 |

Margin minus the KL-only control, in points of hit@N at the N the
margin was trained for, 95% intervals over items:

| Loss | N | Both epochs chosen by held-out hit@N | Both epochs chosen by their own objective |
| --- | --- | --- | --- |
| margin only | 10 | +11.6 [+10.3, +13.0] | +11.5 [+10.0, +13.0] |
| margin only | 50 | +5.8 [+4.6, +7.1] | +6.5 [+5.3, +7.8] |
| margin only | 120 | +3.3 [+2.4, +4.4] | +4.3 [+3.3, +5.4] |
| KL + margin | 10 | +11.4 [+10.2, +12.6] | +10.9 [+9.6, +12.1] |
| KL + margin | 50 | +5.0 [+4.1, +6.1] | +5.7 [+4.8, +6.8] |
| KL + margin | 120 | +3.0 [+2.3, +3.8] | +3.7 [+2.9, +4.6] |

The first column is the same-metric comparison. Choosing the control's
epoch by held-out hit@N instead of KL moves its own test hit@N by
−0.2 [−1.1, +0.5] at 10, +0.6 [−0.1, +1.3] at 50 and +0.8 [+0.3, +1.4]
at 120, so the selection rule explains under a point of any gap.

What this shows:

- **The margin loss is the largest effect measured in this folder.**
  The reliable-90% list falls from 128 folders to 41 to 47, and the
  first page from 3 folders to 2. Top-1 rises from 34% to as much as
  43%.
- **A small N helps the tail too.** The margin at 10, alone, improves
  hit@50 by +6.2 [+5.0, +7.4] and hit@120 by +3.7 [+2.6, +4.7] over the
  control, about as much as the margins trained at 50 and 120 do at
  their own N. Against the margin at 10, the margin at 120 gains
  0.6 [0.1, 1.1] points of hit@120 and loses 2.7 [1.8, 3.5] points of
  hit@10; the margin at 50 gains 0.6 [0.2, 1.0] at 120 and loses
  1.1 [0.5, 1.8] at 10.
- **Adding KL keeps most of the gain and most of the KL.** KL + margin
  at 10 has test KL 1.64 against 1.48 for the control and 2.29 for the
  margin alone, with hit@10 within a point of the margin alone.
- **Margin-only runs peak early** (best epoch 18 to 25 of 100) and the
  mixing weight ends small and negative. KL + margin runs train for
  the full 100 epochs.
- The frozen baseline cannot gain from this loss. Its one parameter
  scales every score and does not change the order.

The margin and the weights were not varied, and the margin was tried at
one head count and one k.

## Hop teacher against a leaky Laplacian spread

No training. `teacher_spread.py` compares two ways of spreading weight
around an item's true folder, on the actual folder tree:

- **teacher**: `softmax(−hops / T)` over all folders, the target the
  sweeps train on (at T = 1);
- **leaky**: `g (L + g I)⁻¹ e_s`, with `L` the tree's Laplacian on unit
  edges, `s` the true folder and `g` the leak. It sums to 1. This is
  the "leaky" problem of `prototypes/tree_distance_potentials` (#4471,
  #4472), solved here with SciPy.

### Reach: weight within r hops

Share of weight within r hops of the true folder, %, averaged over the
2,129 test items. No 95% interval is wider than 2.1 points.

| Teacher temperature | On the true folder | Within 1 | Within 2 | Within 3 | Within 5 | Mean hops |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 54.6 | 79.1 | 92.5 | 97.7 | 99.9 | 0.77 |
| 1 | 13.7 | 28.9 | 46.2 | 61.4 | 85.9 | 3.02 |
| 2 | 1.4 | 5.1 | 11.7 | 20.3 | 45.1 | 6.13 |
| 4 | 0.2 | 1.2 | 3.3 | 7.2 | 22.2 | 8.27 |
| 6 | 0.1 | 0.7 | 2.0 | 4.7 | 16.3 | 9.00 |

| Leak g | On the true folder | Within 1 | Within 2 | Within 3 | Within 5 | Mean hops |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 2.1 | 9.3 | 21.7 | 36.2 | 67.1 | 4.58 |
| 0.03 | 4.8 | 17.3 | 35.9 | 54.1 | 82.6 | 3.53 |
| 0.1 | 10.8 | 31.3 | 55.8 | 74.3 | 93.9 | 2.51 |
| 0.3 | 21.1 | 49.3 | 74.6 | 88.6 | 98.5 | 1.73 |
| 1 | 38.3 | 71.1 | 90.1 | 97.0 | 99.8 | 1.05 |
| 3 | 56.6 | 86.9 | 97.2 | 99.4 | 100.0 | 0.60 |
| 10 | 74.3 | 96.1 | 99.6 | 100.0 | 100.0 | 0.30 |
| 30 | 85.9 | 99.0 | 99.9 | 100.0 | 100.0 | 0.15 |

The closest leak for each temperature, by the largest gap over the
shares within 1, 2, 3 and 5 hops, on a grid from 0.001 to 100:

| Temperature | Closest leak | Largest gap, points | Teacher: within 1 / 2 / 3 / 5 | Leaky: within 1 / 2 / 3 / 5 |
| --- | --- | --- | --- | --- |
| 0.5 | 1.58 | 1.3 | 79.1 / 92.5 / 97.7 / 99.9 | 78.6 / 93.8 / 98.4 / 99.9 |
| 1 | 0.063 | 5.5 | 28.9 / 46.2 / 61.4 / 85.9 | 25.2 / 47.8 / 66.8 / 90.4 |
| 2 | 0.0025 | 1.3 | 5.1 / 11.7 / 20.3 / 45.1 | 4.0 / 10.4 / 19.4 / 46.3 |
| 4 | 0.001 (grid edge) | 12.0 | 1.2 / 3.3 / 7.2 / 22.2 | 2.2 / 6.1 / 12.3 / 34.2 |
| 6 | 0.001 (grid edge) | 17.8 | 0.7 / 2.0 / 4.7 / 16.3 | 2.2 / 6.1 / 12.3 / 34.2 |

Two runs produced these tables. The first used a finer leak grid and
picked 0.056 for T = 1; the solve-cost table and the unit-edge ranker
table use it. The edge-weight and route tables use 0.063 from the
second run. The two are neighbouring grid points.

- The shapes differ. A leak that matches the teacher within 5 hops
  puts less weight on the true folder itself: at T = 1 the teacher has
  13.7% there and the closest leak 8.0%. The leaky spread has the
  longer tail.
- Temperatures 4 and 6 are not matched. The grid stops at 0.001, and
  the gaps of 12 and 18 points say so.

### Solve cost

Kept apart from reach. One CPU thread, 6,174 folders, per source.

| Temperature | Leak | Teacher row from the hop table, ms | Sparse LU factor, ms | LU solve, ms | CG iterations, median (max) | CG, ms |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 1.58 | 0.06 | 4.7 | 1.0 | 10 (12) | 0.7 |
| 1 | 0.056 | 0.05 | 4.2 | 0.8 | 41 (45) | 2.8 |
| 2 | 0.0025 | 0.05 | 4.2 | 1.0 | 190 (205) | 12.8 |
| 4 and 6 | 0.001 | 0.05 | 4.3 | 1.0 | 283 (303) | 18 |

CG is conjugate gradient with a Jacobi preconditioner to relative
residual 1e-5, the stopping rule of #4472. The teacher row also needs
the all-pairs hop table, built once in 2.0 s. These timings were taken
while training runs shared the machine, so read them as ratios.

- **CG iterations grow as the leak shrinks**: 4 at a leak of 30, 32 at
  0.1, 98 at 0.01, 283 at 0.001. A wider spread costs the iterative
  solver more.
- **The direct solve does not care about the leak.** On a tree the
  sparse LU has no fill, and a solve is about 1 ms at every leak. So a
  wide spread is slow for CG and not for a factorization.

### The spread as a ranker

The student's probabilities are spread over the tree with each kernel,
`score'(f) = Σ q(f') P(f | source f')`, and the true folder is
re-ranked. No retraining. Test split, three seeds.

| Checkpoint | Kernel | hit@1 | hit@10 | hit@50 | hit@120 | List size for reliable 90% | hit@50 minus no kernel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| frozen baseline | none | 34.3 | 69.6 | 83.4 | 88.7 | 176 | – |
| frozen baseline | teacher T = 0.5 | 31.5 | 71.8 | 87.1 | 93.3 | 85 | +3.7 [+2.6, +4.8] |
| frozen baseline | leaky g = 1.58 | 29.8 | 63.8 | 80.3 | 87.4 | 198 | −3.1 [−4.5, −1.7] |
| frozen baseline | teacher T = 1 | 28.9 | 64.5 | 83.0 | 88.7 | 182 | −0.5 [−2.0, +1.1] |
| frozen baseline | leaky g = 0.056 | 22.6 | 56.0 | 76.4 | 85.6 | 230 | −7.0 [−8.7, −5.3] |
| frozen baseline | teacher T = 2 | 15.3 | 44.8 | 59.5 | 68.7 | 645 | −24.0 [−26.4, −21.6] |
| frozen baseline | leaky g = 0.0025 | 17.9 | 41.7 | 60.5 | 72.4 | 522 | −22.9 [−25.1, −20.8] |
| 64 heads, k = 12 | none | 33.9 | 70.5 | 85.5 | 90.7 | 128 | – |
| 64 heads, k = 12 | teacher T = 0.5 | 33.9 | 73.2 | 87.8 | 93.0 | 89 | +2.3 [+1.6, +3.0] |
| 64 heads, k = 12 | leaky g = 1.58 | 28.1 | 63.8 | 82.3 | 89.8 | 140 | −3.2 [−4.4, −2.1] |
| 64 heads, k = 12 | teacher T = 1 | 25.7 | 60.1 | 76.9 | 82.8 | 205 | −8.6 [−10.0, −7.1] |
| 64 heads, k = 12 | leaky g = 0.056 | 21.6 | 53.3 | 76.2 | 86.7 | 201 | −9.3 [−10.9, −7.6] |
| 64 heads, k = 12 | teacher T = 2 | 16.3 | 42.9 | 55.0 | 65.4 | 601 | −30.5 [−32.4, −28.3] |
| 64 heads, k = 12 | leaky g = 0.0025 | 13.6 | 35.6 | 58.6 | 73.9 | 425 | −26.9 [−28.9, −24.8] |

- **A narrow hop kernel helps without training.** Spreading with the
  teacher at T = 0.5 cuts the reliable-90% list from 176 to 85 on the
  frozen baseline and from 128 to 89 on the layer. T = 0.5 was the
  narrowest of five tried and was picked on the test split, so this
  needs a held-out choice before it counts.
- **The matched leaky kernel does not help**, at any pair. With the
  same weight within 5 hops it has less on the source folder, and
  re-ranking loses top-1 and hit@10 quickly.
- **Wide kernels of either kind hurt.** Everything at T = 1 and wider
  is worse than no kernel.
- The spread as a *teacher* (training against it) was not run. It
  needs training runs.

### A conductance per edge

`--edge-weights gloss` gives each parent–child edge a conductance in
place of 1: `0.1 +` the TF-IDF cosine between the two synsets' WordNet
lemmas and gloss, scaled to a mean of 1. The overlap is lexical and
does not use MiniLM, so the edge weights do not repeat what the student
already knows. The middle 90% of edges get 0.38 to 2.04; 4% share no
word.

| Leak | Edges | On the true folder | Within 1 | Within 2 | Within 3 | Within 5 | Mean hops | CG iterations, median (max) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.58 | unit | 45.9 | 78.6 | 93.8 | 98.4 | 99.9 | 0.84 | 10 (12) |
| 1.58 | gloss-weighted | 47.9 | 80.7 | 94.5 | 98.6 | 99.9 | 0.79 | 10 (13) |
| 0.063 | unit | 8.0 | 25.2 | 47.8 | 66.8 | 90.4 | 2.88 | 40 (43) |
| 0.063 | gloss-weighted | 9.4 | 28.2 | 51.7 | 70.6 | 92.2 | 2.70 | 41 (49) |
| 0.0025 | unit | 0.7 | 4.0 | 10.4 | 19.4 | 46.3 | 6.01 | 190 (205) |
| 0.0025 | gloss-weighted | 0.9 | 4.7 | 12.2 | 22.5 | 50.9 | 5.70 | 200 (207) |

As a ranker, gloss-weighted minus unit edges at the same leak, points:

| Checkpoint | Leak | hit@10 | hit@50 | hit@120 |
| --- | --- | --- | --- | --- |
| frozen baseline | 0.063 | +0.7 [−0.2, +1.6] | +1.5 [+0.8, +2.2] | +0.6 [+0.0, +1.1] |
| frozen baseline | 0.0025 | +1.5 [+0.6, +2.4] | +2.4 [+1.4, +3.4] | +1.8 [+1.0, +2.6] |
| 64 heads, k = 12 | 0.063 | +1.6 [+1.1, +2.2] | +0.8 [+0.3, +1.3] | +0.3 [−0.0, +0.5] |
| 64 heads, k = 12 | 0.0025 | +2.1 [+1.4, +2.8] | +1.5 [+0.8, +2.2] | +1.2 [+0.6, +1.7] |

- The weighted spread stays a little closer to the source and is 1 to
  2 points better than unit edges as a ranker, with intervals that
  mostly exclude zero. It is still well behind no kernel at these
  leaks.
- CG needs a few more iterations (the worst case rises from 45 to 49
  at a leak of 0.063).
- The floor of 0.1 and the mean-1 scaling were chosen once and not
  varied. Part of the gain may be the tighter spread, not which edges
  are favoured: the leak was not re-matched after weighting.

### One route or several

**The fixture is a tree.** `build_data.py` keeps each synset's first
hypernym only. The hop teacher, every training run and every "within r
hops" radius above use that tree, and on it every item has one route.

In WordNet itself, under "whole, unit":

- 515 of 27,457 synsets have more than one hypernym, 465 with two or
  more inside the set;
- 139 folders have a second parent folder (141 extra edges);
- 211 of the 2,129 test items are multi-path in the graph with every
  hypernym kept: 22 have two parent folders themselves and 195 sit
  under a folder that has two (some are both). The number of routes to
  the root is 2 for most of them, 3 at the 95th percentile, 4 at most.

So the leaky spread was also solved on the graph with every hypernym
edge between folders. Share of weight, still measured in tree hops:

| Leak | Graph | On the true folder | Within 1 | Within 2 | Within 3 | Within 5 | CG iterations, median (max) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.58 | tree | 45.9 | 78.6 | 93.8 | 98.4 | 99.9 | 10 (12) |
| 1.58 | all hypernyms | 45.4 | 77.4 | 92.4 | 97.0 | 99.2 | 11 (12) |
| 0.063 | tree | 8.0 | 25.2 | 47.8 | 66.8 | 90.4 | 40 (43) |
| 0.063 | all hypernyms | 7.6 | 23.8 | 44.6 | 62.1 | 85.4 | 41 (44) |
| 0.0025 | tree | 0.7 | 4.0 | 10.4 | 19.4 | 46.3 | 190 (205) |
| 0.0025 | all hypernyms | 0.6 | 3.5 | 9.0 | 16.7 | 40.5 | 187 (205) |

Recall as a ranker, split by group, frozen baseline and the layer at
the leak matched to T = 1 (0.063). The bracket is the difference from
the reference, in points, with a 95% interval over the group's items.

| Checkpoint | Kernel | Reference | Single-path hit@10 | hit@50 | hit@120 | Multi-path hit@10 | hit@50 | hit@120 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen baseline | none | – | 69.0 | 82.8 | 88.4 | 74.4 | 89.1 | 91.0 |
| frozen baseline | teacher T = 1 | none | 63.7 (−5.4 [−7.5, −3.3]) | 82.7 (−0.1 [−1.9, +1.6]) | 88.6 (+0.2 [−1.4, +1.8]) | 72.0 (−2.4 [−7.6, +2.8]) | 85.3 (−3.8 [−7.6, +0.0]) | 89.6 (−1.4 [−5.2, +2.4]) |
| frozen baseline | leaky, tree | none | 54.6 (−14.4 [−16.5, −12.4]) | 74.9 (−7.9 [−9.8, −5.9]) | 84.5 (−3.9 [−5.6, −2.4]) | 73.5 (−0.9 [−6.6, +4.3]) | 93.8 (+4.7 [+0.0, +8.5]) | 97.2 (+6.2 [+2.4, +10.0]) |
| frozen baseline | gloss-weighted, tree | none | 55.6 (−13.5 [−15.4, −11.4]) | 76.4 (−6.4 [−8.3, −4.4]) | 85.1 (−3.3 [−4.8, −1.9]) | 72.0 (−2.4 [−7.6, +2.8]) | 94.3 (+5.2 [+0.9, +9.0]) | 97.6 (+6.6 [+3.3, +10.4]) |
| frozen baseline | leaky, all hypernyms | leaky, tree | 54.4 (−0.2 [−0.7, +0.4]) | 74.7 (−0.2 [−0.7, +0.4]) | 84.9 (+0.4 [+0.0, +0.7]) | 65.9 (−7.6 [−11.8, −4.3]) | 91.5 (−2.4 [−5.2, −0.5]) | 98.6 (+1.4 [+0.0, +3.3]) |
| frozen baseline | gloss-weighted, all hypernyms | gloss-weighted, tree | 55.5 (−0.1 [−0.7, +0.5]) | 76.2 (−0.3 [−0.7, +0.2]) | 85.6 (+0.4 [+0.1, +0.8]) | 64.9 (−7.1 [−10.9, −3.8]) | 91.9 (−2.4 [−5.2, +0.0]) | 97.6 (+0.0 [−1.9, +1.9]) |
| 64 heads, k = 12 | none | – | 69.6 | 84.6 | 90.2 | 78.7 | 93.4 | 95.9 |
| 64 heads, k = 12 | teacher T = 1 | none | 59.2 (−10.3 [−12.3, −8.4]) | 76.4 (−8.2 [−9.8, −6.7]) | 82.7 (−7.5 [−9.0, −6.0]) | 68.2 (−10.4 [−14.9, −6.0]) | 81.0 (−12.3 [−17.2, −7.9]) | 84.2 (−11.7 [−15.6, −7.7]) |
| 64 heads, k = 12 | leaky, tree | none | 52.0 (−17.5 [−19.5, −15.6]) | 75.2 (−9.4 [−11.1, −7.7]) | 86.0 (−4.2 [−5.6, −2.7]) | 72.2 (−6.5 [−11.1, −1.9]) | 91.3 (−2.1 [−5.4, +0.8]) | 96.2 (+0.3 [−1.9, +2.7]) |
| 64 heads, k = 12 | gloss-weighted, tree | none | 53.8 (−15.8 [−17.8, −14.0]) | 76.1 (−8.6 [−10.2, −6.9]) | 86.2 (−3.9 [−5.4, −2.6]) | 72.7 (−6.0 [−10.3, −1.6]) | 91.8 (−1.6 [−4.6, +1.3]) | 96.8 (+0.9 [−0.8, +3.0]) |
| 64 heads, k = 12 | leaky, all hypernyms | leaky, tree | 52.3 (+0.3 [−0.2, +0.8]) | 75.4 (+0.1 [−0.3, +0.5]) | 85.7 (−0.3 [−0.6, +0.0]) | 67.6 (−4.6 [−7.4, −2.1]) | 88.6 (−2.7 [−4.9, −0.9]) | 96.2 (−0.0 [−1.1, +1.3]) |
| 64 heads, k = 12 | gloss-weighted, all hypernyms | gloss-weighted, tree | 54.0 (+0.2 [−0.2, +0.6]) | 75.8 (−0.2 [−0.6, +0.1]) | 86.0 (−0.2 [−0.5, +0.1]) | 67.5 (−5.2 [−8.1, −2.5]) | 88.6 (−3.2 [−5.7, −1.1]) | 95.7 (−1.1 [−2.7, +0.5]) |

- **Multi-path items are where the leaky spread differs most.** On the
  frozen baseline the tree kernel loses 4 to 14 points on single-path
  items and gains 5 to 6 points at 50 and 120 folders on multi-path
  ones. The hop teacher at T = 1 shows no such split. This is on the
  tree, where these items still have one route; they differ in sitting
  under the 139 folders that have a second parent.
- **Adding the second routes does not help on this benchmark.** On
  multi-path items the all-hypernyms graph is 5 to 8 points worse at
  hit@10 than the same kernel on the tree, and makes no clear
  difference at 120. Single-path items do not move.
- **That comparison is tilted against the extra routes.** The fixture
  scores one folder as correct, the first hypernym. A second route
  moves weight toward the item's other parent, which the benchmark
  counts as a miss. The multiplicity effect needs a benchmark where
  either parent counts, or a graph teacher to train against.
- 211 items is a small group. Its intervals are several points wide.

The same table at the leak matched to T = 2 is in
`results_teacher_spread.json`, and the unit-edge ranker rows for all
five temperatures are in `results_teacher_spread_all_temperatures.json`.

### Items still missed at 120 folders

64 heads, k = 12, KL only, seed 1: 199 of 2,129 test items.

- The model's top pick is a median of 4 hops from the true folder for
  missed items (quartiles 3 and 7), against 1 hop for found items.
- **Half of the missed items have a top-10 pick within 2 hops of the
  true folder, and 86% have one within 4 hops.** The model is usually
  in the right area and ranks the exact folder low.
- The true folder is no deeper for missed items (median depth 6 for
  both).

A random sample, by rank of the true folder:

| Item | True folder | Rank | Top picks (hops to the true folder) |
| --- | --- | --- | --- |
| mestiza: a woman of mixed racial ancestry | woman, adult female | 122 | Amerindian, Native American (3); Oriental, oriental person (5); Indian (5) |
| chinoiserie: a style in art reflecting Chinese influence | genre | 126 | art, fine art (1); plastic art (2); graphic art (2) |
| lightweight: a professional boxer who weighs between 131 and 135 pounds | prizefighter, gladiator | 177 | boxer, pugilist (1); supporter, protagonist, … (5); communicator (4) |
| rapporteur: a recorder appointed by a committee to prepare reports of the meetings | registrar, record-keeper, recorder | 212 | conference call (14); official, functionary (1); litigant, litigator (6) |
| alkali grass, Zigadenus elegans: plant of western North America having grasslike leaves | death camas, zigadene | 259 | liliaceous plant (1); cereal, cereal grass (7); rye grass, ryegrass (7) |
| pitprop, sprag: a wooden prop used to support the roof of a mine | prop | 260 | ingot, metal bar, block of metal (6); supporting tower (5); roofing material (6) |
| strawberry blite, …: European annual with clusters of greenish flowers | goosefoot | 374 | soapberry vine (4); strawberry (2); clintonia, Clinton's lily (5) |
| radiographer: a person who makes radiographs | specialist, medical specialist | 378 | reporter, newsman, newsperson (8); orator, speechmaker, … (10); communicator (7) |
| rifleman: someone skilled in the use of a rifle | marksman, sharpshooter, crack shot | 706 | rifleman (9); primitive, primitive person (4); innocent, inexperienced person (4) |
| platitudinarian: a bore who makes excessive use of platitudes | bore, dullard | 879 | primitive, primitive person (4); disputant, controversialist, eristic (4); layman, layperson, secular (5) |
| hedger: someone who counterbalances one transaction against another | speculator, plunger | 979 | gambler (3); detractor, disparager, … (6); supporter, protagonist, … (4) |
| guppy, rainbow fish, Lebistes reticulatus: small freshwater fish | cyprinodont | 1097 | percoid fish (5); scorpaenoid (5); scombroid (6) |

Several of these are a sensible pick one step from an oddly named or
very general true folder (boxer for prizefighter, art for genre,
liliaceous plant for death camas). Others are real misses (rapporteur,
radiographer). Twelve items is a sample to look at, not a measurement.
This list was taken before the margin-loss results; the margin loss
recovers a large part of this tail.

## Fresh-split test: plan, written before the runs

This section was committed before any of these runs started. The
results go below it.

**Why.** The margin loss, its N, and the hop re-ranker's temperature
were all judged on the original test split. This repeats the three
candidates on items no evaluation or choice has looked at.

**Split.** `--split-seed 1`. Its 2,128 held-out and 2,129 test items
are drawn only from the original *training* items. The original
held-out and test items go into its training set. No item of the new
held-out or test split was in the original held-out or test split.

**Runs.** 64 heads, k = 12, routing temperature 0.1, 100 epochs, the
same learning rates, seeds 1 to 5, for each of:

1. KL only;
2. top-10 margin only (margin 1);
3. KL + top-10 margin (weight 1 each).

**Checkpoint rule, the same for all three.** The epoch with the highest
held-out hit@10, the earliest one on a tie (`--select-hits 10`). The
epoch with the best held-out value of each run's own objective is
reported next to it as a secondary result.

**What is compared.** On the new test split, mean over the five seeds,
95% intervals from resampling test items, paired across models:

- primary: hit@10, margin only minus KL only, and KL + margin minus KL
  only;
- also: hit@50, hit@120, the list size for a reliable 90%, and the
  list size for 50%.

**Hop re-ranker, a separate candidate.** The student's probabilities
are spread with `softmax(−hops / T)` and re-ranked, on the checkpoints
chosen above. T is chosen per model from 0.25, 0.35, 0.5, 0.7 and 1.0
as the one with the highest held-out hit@50, mean over seeds. It is
then scored once on the new test split against no re-ranking.

**Several routes.** For test items with more than one parent folder,
recall is scored two ways: the designated parent (the first hypernym,
as before) and any valid parent (the best rank over the item's parent
folders). Both are reported for no kernel, the leaky spread on the
tree, and the leaky spread on the all-hypernyms graph, at leaks 1.58
and 0.063.

**Misses after margin training.** For every model and seed, the items
still missed at 120 folders: how many, how far the top pick is from the
true folder, and the share with a top-10 pick within 2 and within 4
hops.

### Fresh-split results

Run after the plan above was committed (`6a1041d`), with no change to
it. 2,129 new test items, five seeds, epoch chosen by held-out hit@10.

| Loss | Test KL | hit@1 | hit@10 | hit@50 | hit@120 | List size for reliable 90% | Measured list size at 90% | First page (50%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen baseline | – | 35.7 | 70.3 | 83.7 | 89.1 | 176 | 148 [114, 176] | 3 |
| KL only | 1.528 | 33.4 | 70.3 | 85.8 | 91.4 | 114 | 93 [77, 114] | 3 |
| margin at 10 only | 2.292 | 43.1 | 83.1 | 91.7 | 94.5 | 44 | 33 [24, 44] | 2 |
| KL + margin at 10 | 1.715 | 42.2 | 82.3 | 91.4 | 94.6 | 48 | 37 [28, 48] | 2 |

Minus KL only, in points, 95% intervals over test items:

| Loss | hit@10 (primary) | hit@50 | hit@120 |
| --- | --- | --- | --- |
| margin at 10 only | +12.8 [+11.4, +14.3] | +5.9 [+4.8, +7.1] | +3.1 [+2.2, +4.0] |
| KL + margin at 10 | +12.0 [+10.7, +13.3] | +5.6 [+4.7, +6.6] | +3.2 [+2.4, +4.0] |

Secondary, each run's epoch chosen by its own held-out objective: the
reliable-90% list is 118 folders for KL only, 42 for the margin alone
and 45 for KL + margin, and the hit@10 gains over KL only are
+13.9 [+12.4, +15.3] and +11.5 [+10.2, +12.9].

- **The margin result holds on items nothing had been tuned on.** The
  gains match the original split (+11.6 and +11.4 at hit@10 there), and
  the reliable-90% list is again 44 to 48 folders against 114.
- **The two margin losses are close.** KL + margin is
  0.9 [0.1, 1.7] points behind the margin alone at hit@10 and level at
  50 and 120 (−0.3 [−0.9, +0.3] and +0.1 [−0.4, +0.6]), for a test KL
  of 1.72 against 2.29.

**Hop re-ranker, temperature chosen on held-out data.** Held-out hit@50
picked T = 0.5 for all three models, the same value the original test
split had picked.

| Model | Held-out hit@50: none / 0.25 / 0.35 / 0.5 / 0.7 / 1.0 | Test hit@10: none → re-ranked | Test hit@50 | Test hit@120 |
| --- | --- | --- | --- | --- |
| KL only | 85.4 / 85.8 / 86.8 / **87.7** / 84.9 / 76.5 | 70.3 → 71.3 (+1.0 [+0.1, +2.0]) | 85.8 → 88.0 (+2.3 [+1.6, +3.0]) | 91.4 → 93.4 (+1.9 [+1.3, +2.5]) |
| margin at 10 only | 91.1 / 91.4 / 92.0 / **92.6** / 92.1 / 87.8 | 83.1 → 81.3 (−1.8 [−2.6, −1.1]) | 91.7 → 92.4 (+0.7 [+0.2, +1.2]) | 94.5 → 95.7 (+1.2 [+0.7, +1.7]) |
| KL + margin at 10 | 91.2 / 91.6 / 92.1 / **92.5** / 91.3 / 85.0 | 82.3 → 81.4 (−0.9 [−1.6, −0.3]) | 91.4 → 92.6 (+1.3 [+0.7, +1.8]) | 94.6 → 96.1 (+1.4 [+0.9, +1.9]) |

- **The re-ranker's gain on the KL-only model holds up**: about 2
  points at 50 and 120 folders with a held-out choice of temperature.
- **On the margin models it is a trade.** It adds about 1 point at 50
  and 120 and takes 1 to 2 points off hit@10. The margin loss has
  already taken most of what the re-ranker offered.

**Several routes: designated parent against any valid parent.** 27 of
the 2,129 test items have more than one parent folder. Hit rates, %,
mean of five seeds; brackets are the difference from no kernel under
the same scoring.

| Model | Kernel | Designated hit@10 | hit@50 | hit@120 | Any parent hit@10 | hit@50 | hit@120 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KL only | none | 70.4 | 87.4 | 92.6 | 83.0 | 91.1 | 96.3 |
| KL only | leaky, tree, g = 1.58 | 74.8 (+4.4 [−0.7, +11.1]) | 91.1 | 95.6 | 88.1 (+5.2 [+0.7, +11.1]) | 93.3 | 96.3 |
| KL only | leaky, all hypernyms, g = 1.58 | 74.8 (+4.4 [−2.2, +11.9]) | 91.9 | 96.3 | 88.1 (+5.2 [+0.7, +11.1]) | 93.3 | 96.3 |
| KL only | leaky, tree, g = 0.063 | 64.4 (−5.9 [−20.7, +8.1]) | 87.4 | 94.1 | 74.8 (−8.1 [−25.2, +8.2]) | 95.6 | 96.3 |
| KL only | leaky, all hypernyms, g = 0.063 | 67.4 (−3.0 [−17.8, +11.9]) | 87.4 | 95.6 | 77.0 (−5.9 [−20.7, +9.6]) | 95.6 | 96.3 |
| margin at 10 only | none | 81.5 | 93.3 | 94.8 | 96.3 | 98.5 | 100.0 |
| margin at 10 only | leaky, tree, g = 0.063 | 67.4 (−14.1 [−25.9, −2.2]) | 91.9 | 98.5 | 80.7 (−15.6 [−29.6, −4.4]) | 96.3 | 99.3 |
| margin at 10 only | leaky, all hypernyms, g = 0.063 | 71.1 (−10.4 [−23.7, +2.2]) | 93.3 | 98.5 | 85.2 (−11.1 [−22.2, −2.2]) | 97.0 | 99.3 |
| KL + margin at 10 | none | 80.7 | 90.4 | 95.6 | 92.6 | 96.3 | 98.5 |
| KL + margin at 10 | leaky, tree, g = 0.063 | 64.4 (−16.3 [−27.4, −4.4]) | 88.1 | 97.8 | 78.5 (−14.1 [−24.4, −4.4]) | 93.3 | 97.8 |
| KL + margin at 10 | leaky, all hypernyms, g = 0.063 | 68.1 (−12.6 [−26.7, +1.5]) | 85.9 | 97.8 | 84.4 (−8.1 [−16.3, −2.2]) | 92.6 | 97.8 |

- **Scoring any valid parent raises recall for these items by a lot
  with no kernel at all**: hit@10 goes from 70% to 83% for KL only and
  from 82% to 96% for the margin alone. Much of what counted as a miss
  for a two-parent item was the model choosing its other parent.
- **With the wider leak the all-hypernyms graph is 2 to 6 points ahead
  of the tree at hit@10 under either scoring**, where the earlier,
  larger multi-path group showed it behind. No interval was computed
  for that difference, and with 27 items the intervals against no
  kernel are 15 to 30 points wide, so this does not settle whether
  extra routes help or hurt. At the narrow leak the two graphs are the same.
- This group is the items with two parent folders themselves. An item
  under a folder that has two parents still has one correct folder, so
  the two scorings agree for it.
- Settling it needs more two-parent items than one test split holds.
  The full rows are in `results_fresh_split.json`.

**Misses left at 120 folders, by seed.**

| Model | Missed items of 2,129, by seed | Median hops from the top pick to the true folder | A top-10 pick within 2 hops | Within 4 hops |
| --- | --- | --- | --- | --- |
| KL only | 177, 180, 194, 170, 190 | 5 in every seed | 49% (48–50%) | 80% (79–81%) |
| margin at 10 only | 117, 113, 112, 119, 123 | 5 or 6 | 53% (45–58%) | 78% (72–81%) |
| KL + margin at 10 | 109, 116, 114, 118, 113 | 5 in every seed | 56% (54–59%) | 81% (79–83%) |

- Margin training removes about 65 of the 180 misses.
- **The misses that remain look like the ones before**: about half
  still have a top-10 pick within 2 hops of the true folder and about
  80% within 4. The remaining tail is still mostly near misses, not
  items placed far from where the model looks.

### The hop kernel without an all-pairs table

`tree_two_pass.py`, on the fresh split's KL-only model (seed 1) and its
2,129 test items. The sweep's tree has 6,174 folders. A folder's degree
is its parent plus its child folders: the median is 1, the 90th
percentile 4, the 99th 13 and the largest 167.

**An exact leak per node.** With unit edges and a leak of
`(1 − r)(1/r − (d − 1))` at a node with d neighbours, `r = exp(−1/T)`,
the solution for a source s is proportional to `r^hops(s, ·)`, for
every source. The leak is negative when d is above `1 + 1/r`.

| Temperature | Kept per hop, r | Largest degree with a nonnegative leak | Folders above it | Exact-leak solve against r^hops, largest error |
| --- | --- | --- | --- | --- |
| 0.25 | 0.018 | 55 | 4 (0.1%) | 4e-17 |
| 0.35 | 0.057 | 18 | 32 (0.5%) | 2e-16 |
| 0.5 | 0.135 | 8 | 133 (2.2%) | 2e-16 |
| 0.7 | 0.240 | 5 | 304 (4.9%) | 1e-15 |
| 1.0 | 0.368 | 3 | 624 (10.1%) | 4e-15 |

- At the re-ranker's temperature, 0.5, 133 folders have more than 8
  neighbours, so a network with only nonnegative leaks cannot match the
  hop kernel exactly on this tree.
- The identity itself holds to rounding error at every temperature,
  negative leaks included. With negative leaks it is a linear system
  that still solves, not a passive resistor network.

**Two passes.** The re-ranked score is a sum of `w(x) r^hops(x, f)`
over all folders x. One pass up the tree (each folder's subtree) and
one pass down (everything else, through the parent) give it exactly,
with no all-pairs table. It runs twice: once for each source's
normalizer, once for the scores.

| Temperature | Two passes against the dense kernel, largest difference | Dense: build the kernel, s | Dense: apply, s | Two passes, s | Sparse direct solve of the exact-leak system, s |
| --- | --- | --- | --- | --- | --- |
| 0.25 | 6e-16 | 0.60 | 0.75 | 0.41 | 0.45 |
| 0.35 | 8e-16 | 0.59 | 0.72 | 0.39 | 0.35 |
| 0.5 | 7e-16 | 0.44 | 0.54 | 0.28 | 0.36 |
| 0.7 | 5e-16 | 0.48 | 0.78 | 0.41 | 0.43 |
| 1.0 | 2e-16 | 0.64 | 0.81 | 0.52 | 0.46 |

Times are for all 2,129 items at once, on CPU, one run each.

- **The two-pass sum reproduces the re-ranker** to rounding error. The
  rank of the true folder is identical for every item at four of the
  five temperatures; at 1.0 a 2e-16 difference reorders exact ties.
- **It is about as fast as the dense product and needs far less.** The
  dense route also needs the all-pairs hop table (1.7 s, 6,174 × 6,174
  entries) and a kernel of the same size per temperature. The two
  passes need the parent array.
- **The sparse direct solve costs the same as the two passes** and
  gives the same scores (largest difference 9e-16). On a tree it buys
  nothing over them. Its use is where the two passes do not apply:
  per-edge weights and more than one route.

## Edge-weight family for the leaky re-ranker: plan, written before the run

This section was committed before the run. The results go below it.

**What.** The leaky spread `g (L + g I)⁻¹` as a re-ranker of the
student's probabilities, with four ways to set an edge's resistance.
No training. The fresh split (`--split-seed 1`) and its fifteen
checkpoints (KL only, margin at 10 only, KL + margin at 10; five seeds;
epoch chosen by held-out hit@10).

**Edge forms.** For an edge between folders with n1 and n2 neighbours:

1. unit: R = 1;
2. degree: R = sqrt((n1² + n2²) / E[n²]), E[n²] the mean of n² over
   all folders;
3. gloss: R = 1 / (0.1 + TF-IDF cosine of the two synsets' WordNet
   text), as in the earlier section;
4. degree × gloss: the product of the resistances of 2 and 3.

The conductance is 1/R. Each form's conductances are scaled to a mean
of 1 over the tree's edges, so one leak means a comparable thing in all
four. The graph is the fixture's tree.

**Leaks.** 0.3, 1, 3, 10 and 30, the same value at every folder.

**Selection rule.** For each model, the (form, leak) pair with the
highest held-out hit@50, mean over the five seeds, out of the twenty.
That pair is scored once on the test split. The best leak of each of
the other three forms, chosen the same way, is scored too and reported
as secondary.

**Compared with** no re-ranking and the hop kernel at T = 0.5 (already
chosen on held-out data), on hit@10, hit@50 and hit@120, with 95%
intervals from resampling test items, paired.

**High-degree folders.** For the folder with 167 neighbours: the share
of weight that stays on it, and what reaches its neighbours, with each
form and with the hop kernel; and the same from one of its children
(how much reaches the siblings).

### Edge-weight family: results

Run after the plan above was committed (`d94f6a4`), with no change to
it. Held-out hit@50, %, mean of five seeds; the chosen cell is bold.

| Model | Form | leak 0.3 | 1 | 3 | 10 | 30 |
| --- | --- | --- | --- | --- | --- | --- |
| KL only (none 85.4, hop kernel 87.7) | unit | 82.1 | 83.0 | 83.2 | 83.5 | 84.1 |
| | degree | 81.8 | 83.9 | 85.3 | 86.1 | 85.8 |
| | gloss | 82.0 | 83.0 | 83.4 | 84.1 | 84.6 |
| | degree × gloss | 82.6 | 84.8 | 85.9 | **86.2** | 85.7 |
| margin at 10 only (none 91.1, hop kernel 92.6) | unit | 87.2 | 88.2 | 89.4 | 90.4 | 91.1 |
| | degree | 89.7 | 91.4 | 92.2 | 92.0 | 91.6 |
| | gloss | 87.5 | 88.7 | 90.1 | 91.2 | 91.3 |
| | degree × gloss | 90.4 | 91.9 | **92.2** | 92.0 | 91.5 |
| KL + margin at 10 (none 91.2, hop kernel 92.5) | unit | 87.1 | 87.9 | 89.0 | 90.5 | 91.1 |
| | degree | 88.8 | 90.8 | 92.0 | 92.1 | 91.8 |
| | gloss | 87.1 | 88.2 | 90.1 | 91.1 | 91.3 |
| | degree × gloss | 89.7 | 91.6 | **92.3** | 92.0 | 91.7 |

The chosen pair on the test split, in points of hit rate against no
re-ranking and against the hop kernel at T = 0.5, 95% intervals:

| Model | Chosen form and leak | hit@10 minus none | hit@50 minus none | hit@120 minus none | hit@10 minus hop kernel | hit@50 minus hop kernel | hit@120 minus hop kernel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KL only | degree × gloss, 10 | +0.1 [−0.3, +0.5] | +0.7 [+0.3, +1.2] | +0.9 [+0.6, +1.3] | −0.9 [−1.8, +0.0] | −1.6 [−2.2, −1.0] | −1.0 [−1.5, −0.4] |
| margin at 10 only | degree × gloss, 3 | −1.2 [−1.8, −0.5] | +0.9 [+0.4, +1.4] | +1.0 [+0.6, +1.4] | +0.7 [−0.1, +1.4] | +0.2 [−0.2, +0.7] | −0.2 [−0.6, +0.2] |
| KL + margin at 10 | degree × gloss, 3 | −1.2 [−1.8, −0.6] | +1.1 [+0.5, +1.6] | +1.0 [+0.6, +1.5] | −0.3 [−0.9, +0.4] | −0.2 [−0.6, +0.3] | −0.4 [−0.7, −0.0] |

Secondary, the best leak of each other form, test hit@50 minus none:

| Model | unit | degree | gloss |
| --- | --- | --- | --- |
| KL only | −1.4 [−2.0, −0.8] (leak 30) | +0.6 [+0.2, +1.1] (10) | −0.7 [−1.2, −0.2] (30) |
| margin at 10 only | −0.3 [−0.7, −0.0] (30) | +0.9 [+0.4, +1.4] (3) | +0.0 [−0.2, +0.3] (30) |
| KL + margin at 10 | −0.1 [−0.5, +0.3] (30) | +0.8 [+0.4, +1.2] (10) | +0.2 [−0.1, +0.5] (30) |

- **The degree form is what makes the leaky re-ranker work.** With unit
  or gloss edges it is no better than no re-ranking at any leak, and
  the best leak is the largest tried, which is the least spreading.
  With the degree form it gains about a point at 50 and 120 folders on
  all three models, at a leak inside the grid.
- **Adding gloss weights to the degree form changes little.** It was
  chosen on held-out data each time, but by 0.1 to 0.3 points, and on
  test the two are within 0.2 points at hit@50.
- **Against the hop kernel:** behind on the KL-only model (−1.6 at
  hit@50), level on the two margin models at 50 and 120. On the margin
  alone it costs less at hit@10 (−1.2 against −1.8 for the hop
  kernel), a difference of +0.7 [−0.1, +1.4].
- So a weighted Laplacian is not ruled out. One form with one free
  parameter matched the hop kernel on the stronger models. It has not
  beaten it, and other forms were not tried.

**The busiest folder** has 167 neighbours (166 child folders). E[n²] is
18.6, so each of its child edges has a degree-form conductance of 0.032
against a median of 0.87 over all edges. Share of weight, %:

| Spread | From the busy folder: stays | reaches its neighbours, total | each neighbour | From one of its children: stays | reaches the busy folder | reaches the siblings, total |
| --- | --- | --- | --- | --- | --- | --- |
| hop kernel, T = 0.5 | 3.1 | 71.1 | 0.43 | 17.9 | 2.4 | 54.2 |
| unit, leak 3 | 2.2 | 73.3 | 0.44 | 60.3 | 0.4 | 14.6 |
| unit, leak 10 | 6.1 | 81.9 | 0.49 | 80.5 | 0.5 | 6.5 |
| degree, leak 3 | 36.3 | 47.9 | 0.29 | 74.8 | 0.3 | 0.4 |
| degree, leak 10 | 65.4 | 30.2 | 0.18 | 87.1 | 0.2 | 0.1 |
| degree × gloss, leak 3 | 55.4 | 35.8 | 0.21 | 79.9 | 0.2 | 0.1 |
| degree × gloss, leak 10 | 80.5 | 17.7 | 0.11 | 90.6 | 0.1 | 0.0 |

- **The hop kernel empties the busy folder.** Weight placed on it
  keeps 3% there and sends 71% to its 167 neighbours. Weight placed on
  one of its children sends 54% to the 165 siblings and keeps 18%.
- **The degree form keeps it home.** The busy folder keeps 36 to 80%
  of its own weight, and a child sends its siblings under half a
  percent. Unit edges behave like the hop kernel at the busy folder
  itself.

The full rows are in `results_edge_family.json`.

## Learned edge weights for the leaky re-ranker: plan, written before the run

This section was committed before the run. The results go below it.

**What.** The same re-ranker, `g (L + g I)⁻¹` applied to the student's
probabilities, with its edge conductances trained. The students stay
frozen: the fresh split's fifteen checkpoints. One set of re-ranker
parameters per model and graph, shared by that model's five seeds.

**Step 1, three global parameters.** For an edge between folders with
n1 and n2 neighbours and gloss similarity s:

    conductance ∝ ((n1² + n2²) / E[n²])^(−α/2) · (0.1 + s)^β

scaled to a mean of 1, with leak g. α = 1, β = 1 is the degree × gloss
form; α = 1, β = 0 the degree form; α = β = 0 unit edges. Training
starts from α = 1, β = 1 and the leak chosen for that model in the
edge-weight family (10 for KL only, 3 for the two margin models).

- Loss: the top-10 margin loss (margin 1) on the log of the re-ranked
  scores, against the designated folder.
- Data: 3,000 training-split items per seed, drawn once, 15,000 per
  model. Adam on (α, β, ln g), learning rate 0.05, 150 steps of 1,024
  items. Gradients go through the solve by one adjoint solve per step.
- **Selection rule:** held-out hit@50, mean over the five seeds, is
  measured at step 0 and every 10 steps. The step with the highest
  value is kept; step 0 is the fixed setting, so it can win.
- It is scored once on the test split against no re-ranking, the fixed
  degree × gloss setting, and the hop kernel at T = 0.5, on hit@10,
  hit@50 and hit@120 with paired 95% intervals.

A known weakness, stated in advance: the students were trained on the
training items, so their scores there are sharper than on new items.
A re-ranker trained on them may learn to spread less than new items
need. The held-out selection guards the choice of step, not the
direction training moves in.

**Step 2, a correction per edge, only where step 1 helps.** For a
model whose kept step beats step 0 by at least 0.2 points of held-out
hit@50: multiply each edge's conductance by exp(δ_e), δ starting at 0,
with a penalty λ · mean(δ²) pulling it toward step 1's form. λ is 1,
0.1 or 0.01, Adam at 0.02 for 300 steps, and the (λ, step) with the
highest held-out hit@50 is kept and scored the same way. If no model
passes the 0.2-point gate, step 2 is not run.

**Step 3, several parents.** Step 1 is also run on the graph with
every hypernym edge between folders (degrees counted in that graph).
Every item with more than one parent folder outside the training split
(held-out and test together) is scored against the designated parent
and against any valid parent, for: no re-ranking, the hop kernel, and
the fixed and the learned setting on each graph. The count of such
items is reported. The held-out half of them took part in choosing the
step, which is a small leak and is why they are reported together with
the count.

### Learned edge weights: results

Run after the plan above was committed (`375e0ed`), with no change to
it. The adjoint gradient was checked against finite differences first
(agreement to seven digits).

**Step 1, three global parameters.** Held-out hit@50, %, mean of five
seeds, and where training went:

| Model | Graph | Step 0 (fixed) | Best | Kept step | α, β, leak at the kept step | α, β, leak after 150 steps |
| --- | --- | --- | --- | --- | --- | --- |
| KL only | tree | 86.2 | 86.5 | 140 | 2.23, −0.26, 5.0 | 2.25, −0.20, 5.5 |
| KL only | all hypernyms | 86.2 | 86.6 | 150 | 2.24, −0.22, 5.1 | 2.24, −0.22, 5.1 |
| margin at 10 only | tree | 92.2 | 92.2 | 0 | 1, 1, 3 (unchanged) | 2.10, −0.34, 23.0 |
| margin at 10 only | all hypernyms | 92.2 | 92.2 | 0 | 1, 1, 3 (unchanged) | 2.07, −0.21, 23.3 |
| KL + margin at 10 | tree | 92.3 | 92.3 | 0 | 1, 1, 3 (unchanged) | 2.14, 0.18, 24.7 |
| KL + margin at 10 | all hypernyms | 92.3 | 92.3 | 0 | 1, 1, 3 (unchanged) | 2.11, 0.17, 24.9 |

- **In every run the degree exponent rises from 1 to about 2.1 to 2.2
  and the gloss exponent falls to about 0.** Training wants busy
  folders penalized harder than the square-root form does, and has no
  use for the gloss weights.
- **On the KL-only model this helps a little**: +0.3 to +0.4 points of
  held-out hit@50, and on test +0.4 [+0.1, +0.7] at hit@50 over the
  fixed setting, nothing at 120.
- **On the two margin models training makes held-out recall worse**
  from the first steps (92.2 to 91.6, 92.3 to 91.7), so step 0 is kept
  and their test rows are the fixed setting's. The leak runs from 3 to
  about 24, which is the re-ranker switching itself off. This is the
  weakness written into the plan: these students have hit@10 of 90% on
  their training items against 82% on held-out items, so on the
  training items there is little left to fix.

**Step 2, a correction per edge.** Only the KL-only model passed the
0.2-point gate, on both graphs. Held-out hit@50 by penalty weight:
86.6 at λ = 1, 87.3 at 0.1, 87.9 at 0.01. The smallest penalty won,
at the last or next-to-last step, so this is the edge of what was
tried and still improving. The corrections are large there (root mean
square of δ about 1.0, a factor of e on a typical edge).

Test split, KL-only model, hit rate and difference in points:

| Re-ranker | hit@10 | hit@50 | hit@120 | hit@10 minus hop kernel | hit@50 minus hop kernel | hit@120 minus hop kernel |
| --- | --- | --- | --- | --- | --- | --- |
| none | 70.3 | 85.8 | 91.4 | | | |
| hop kernel, T = 0.5 | 71.3 | 88.0 | 93.4 | | | |
| fixed degree × gloss, tree | 70.4 | 86.5 | 92.4 | −0.9 [−1.8, +0.0] | −1.6 [−2.2, −1.0] | −1.0 [−1.5, −0.4] |
| step 1, tree | 70.6 | 86.8 | 92.4 | −0.8 [−1.6, +0.1] | −1.2 [−1.8, −0.6] | −0.9 [−1.4, −0.4] |
| step 2 (per edge), tree | 72.3 | 88.2 | 93.5 | +1.0 [+0.1, +1.9] | +0.1 [−0.4, +0.7] | +0.1 [−0.4, +0.6] |
| step 2 (per edge), all hypernyms | 72.4 | 88.3 | 93.6 | +1.1 [+0.2, +1.9] | +0.3 [−0.3, +0.9] | +0.2 [−0.3, +0.7] |

- **With per-edge weights the Laplacian re-ranker catches the hop
  kernel on the KL-only model** at 50 and 120 folders and is a point
  ahead at 10. Against no re-ranking it is +2.0 [+1.3, +2.7] at
  hit@10 and +2.4 [+1.8, +3.1] at hit@50.
- It is still 10 points of hit@10 behind the margin-trained students
  with no re-ranker at all. Learning the re-ranker does not replace
  the margin loss.
- For the margin models the next thing to try is training the
  re-ranker on items the student did not train on. That was not run.

**Step 3, several parents.** 52 items outside the training split have
more than one parent folder: 25 held-out and 27 test. Hit@10, %, mean
of five seeds:

| Model | Re-ranker | Designated parent | Any valid parent |
| --- | --- | --- | --- |
| KL only | none | 72.7 | 85.4 |
| KL only | hop kernel | 75.0 | 86.2 |
| KL only | fixed, tree / all hypernyms | 72.7 / 73.1 | 84.2 / 84.2 |
| KL only | step 1, tree / all hypernyms | 72.3 / 72.7 | 84.6 / 84.2 |
| KL only | step 2, tree / all hypernyms | 76.5 / 77.3 | 87.3 / 87.7 |
| margin at 10 only | none | 81.9 | 96.2 |
| margin at 10 only | hop kernel | 81.5 | 94.2 |
| margin at 10 only | fixed, tree / all hypernyms | 81.9 / 82.3 | 95.0 / 95.0 |
| KL + margin at 10 | none | 83.1 | 95.4 |
| KL + margin at 10 | hop kernel | 83.1 | 95.0 |
| KL + margin at 10 | fixed, tree / all hypernyms | 84.2 / 84.2 | 96.2 / 96.2 |

- **Tree and all-hypernyms give the same result on these items**, to
  within half a point, under either scoring and for fixed and learned
  weights. With 52 items the intervals against no re-ranking are 4 to
  8 points wide, so a small effect in either direction is not
  excluded. No benefit from the second routes was found.
- **Counting any valid parent is worth 11 to 14 points of hit@10** on
  these items, with or without a re-ranker. That is the larger effect:
  the students often rank the item's other parent first.
- The training loss used the designated parent only. A loss that
  accepts any valid parent was not tried.

The full rows, traces and intervals are in `results_learn_edges.json`.

### The effective degree exponent of the learned network

`edge_slope.py`, on the step-1 network learned for the KL-only model on
the tree (α = 2.23, β = −0.26, leak 4.96, from `results_learn_edges.json`).
No training.

For a source at folder u, the potential at a neighbour w divided by the
potential at u is the factor for the hop u → w. It was measured from a
solve at every folder, for all 12,346 directed hops, and its log was
fitted against log sqrt(n_u² + n_w²), the degree term the conductance
is built from.

| Quantity | Slope |
| --- | --- |
| Trained exponent α | 2.23 |
| Edge conductance alone (includes the gloss term) | −2.18 |
| **Measured per-hop factor** | **−2.04** |
| The estimate c / (leak + Σc at the folder entered) | −2.04 |

| Degree of the folder entered | Hops | Median factor | Median Σc at such folders | Leak's share of leak + Σc | Slope of the factor |
| --- | --- | --- | --- | --- | --- |
| 1–2 | 6,116 | 0.144 | 1.09 | 82% | −2.02 |
| 3–5 | 2,697 | 0.111 | 3.26 | 60% | −2.14 |
| 6–15 | 2,085 | 0.028 | 1.72 | 74% | −2.10 |
| 16 and up | 1,448 | 0.003 | 0.60 | 89% | −2.13 |

- **The network acts like an exponent of about 2.0, not 2.2.** The
  measured factor falls with degree at −2.04, against −2.18 for the
  conductance alone.
- **The leak accounts for the gap.** The estimate c / (leak + Σc)
  reproduces the measured factor (root-mean-square log error 0.06) and
  the same slope. The sum of conductances in the denominator falls
  with degree too, which takes back about 0.14 of the exponent.
- **The leak dominates everywhere, most of all at busy folders.** It
  is 60 to 89% of the denominator. Busy folders have the smallest
  conductance sums (median 0.60 at degree 16 and up), because each of
  their many edges is so weak. So the picture is closer to "leak
  dominant, exponent near α" than to "edges dominant, exponent 1".
- The slope is nearly the same in every degree band (−2.02 to −2.14),
  so the effective exponent does not change much between small and
  busy folders.
- Fitted against one end's degree only, the slope is about −0.95.
  That is not a different exponent: each edge's term mixes both ends
  and is set mostly by the busier one, so a single end explains only
  part of it.

This is one learned network, for one model. The α of 2.1 to 2.2 reached
on the other models was at steps that held-out selection rejected.

## Re-ranker fitted on unseen items, and an any-parent loss: plan, written before the runs

This section was committed before the runs. The results go below it.

**Why.** The learned re-ranker was fitted on items its student had
trained on. On the margin students those items left little to fix, and
fitting made held-out recall worse. And its loss counted only the
designated parent as correct.

**Students, retrained with a reserve.** The fresh split
(`--split-seed 1`), with the first 2,128 of its training items left out
of student training (`--reserve 2128`). Those are the *fit* items. The
held-out and test items are the same as before. KL only, margin at 10
only and KL + margin at 10; 64 heads, k = 12; seeds 1 to 5; epoch
chosen by held-out hit@10. So there are four disjoint sets: student
training (14,898 items), fit (2,128), held-out (2,128), test (2,129).
These students see 12% fewer items than the earlier ones, so every
comparison below is made again on them.

**Re-ranker.** As in the previous section, with these changes:

- it is fitted on the fit items only (all 2,128, the five seeds'
  scores for each), never on student-training items;
- two losses: the top-10 margin against the designated parent, and
  the same margin against **any valid parent** (the best-scoring of
  the item's parent folders counts as the true one, and none of them
  counts as a competitor);
- two graphs, tree and all hypernyms, so four fits per model;
- step 1: (α, β, ln g) from (1, 1, the leak chosen before: 10 for KL
  only, 3 for the margin models), Adam 0.05, 150 steps of 1,024 rows;
- step 2, only where step 1's kept step beats step 0 by at least 0.2
  points of held-out hit@50: per-edge corrections with penalty weight
  0.01 or 0.001, Adam 0.02, 400 steps.

**Selection rule.** Unchanged: held-out hit@50 against the designated
parent, mean over seeds, at step 0 and every 10 steps; the best step
is kept, and for step 2 the best (penalty, step). Step 0 can win. The
designated-parent measure is used for selection under both losses so
that the two are chosen the same way.

**Scored once on test** against no re-ranking, the fixed
degree × gloss setting and the hop kernel at T = 0.5: hit@10, hit@50,
hit@120 with paired 95% intervals. The two-parent items in held-out
and test together are scored against the designated parent and against
any valid parent, for each loss and graph.

**What to expect, stated in advance.** About 1% of items have two
parent folders, so the any-parent loss changes the target for about 20
of the 2,128 fit items. A visible effect is only plausible on the
two-parent items, and there are about 50 of those to score.

### Unseen-item fits and the any-parent loss: results

`learn_edges.py --reserve 2128 --losses designated any`, students from
`sweep.py --reserve 2128`; numbers in
`results_learn_edges_reserved.json` and
`results_reserved_training.json`. Hits are percent of test items,
differences are paired with 95% intervals.

**The fit items behave like unseen items.** Student hit@10 on the fit
rows against held-out: 70.0 / 71.0 (KL only), 81.5 / 81.9 (margin
only), 80.6 / 81.1 (KL + margin). 33 of the 2,128 fit items have two
parent folders.

**The students with a reserve**, no re-ranker, and the hop kernel:

| Student | None: hit@10 / 50 / 120 | Hop kernel minus none: @10 | @50 | @120 |
| --- | --- | --- | --- | --- |
| KL only | 70.1 / 85.5 / 91.4 | +1.5 [+0.5, +2.4] | +2.4 [+1.7, +3.1] | +2.0 [+1.4, +2.6] |
| margin at 10 only | 82.5 / 91.5 / 94.4 | -1.4 [-2.2, -0.6] | +0.7 [+0.2, +1.3] | +1.3 [+0.8, +1.7] |
| KL + margin at 10 | 81.7 / 91.4 / 94.7 | -0.6 [-1.4, +0.1] | +1.2 [+0.6, +1.7] | +1.3 [+0.8, +1.8] |

**Step 1 (α, β, leak).** With unseen fit items the margin students no
longer push the leak to 24: every fit that moved ends near α = 2.1,
β = 0 and a leak of 4 to 7. The two losses give the same numbers to
within 0.1 point, so one row per graph is shown (designated parent).

| Student | Graph | Kept step | α, β, leak | Held-out hit@50: start → kept | Test hit@10 / 50 / 120 | Minus fixed: @10 | @50 | Minus hop: @10 | @50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KL only | tree | 100 | 2.07, -0.08, 4.4 | 86.16 → 86.67 | 70.4 / 86.7 / 92.5 | +0.3 [-0.2, +0.7] | +0.4 [+0.1, +0.7] | -1.2 [-2.1, -0.3] | -1.3 [-1.9, -0.6] |
| KL only | all hypernyms | 70 | 2.21, -0.22, 4.6 | 86.23 → 86.79 | 70.4 / 86.8 / 92.6 | +0.3 [-0.2, +0.8] | +0.4 [+0.1, +0.7] | -1.2 [-2.1, -0.3] | -1.2 [-1.8, -0.5] |
| margin only | tree | 0 | 1, 1, 3 (unchanged) | 92.09 → 92.09 | 81.8 / 92.5 / 95.4 | 0 | 0 | +0.7 [+0.0, +1.5] | +0.3 [-0.2, +0.8] |
| margin only | all hypernyms | 60 | 2.01, 0.14, 6.3 | 92.05 → 92.09 | 82.9 / 92.6 / 95.4 | +1.2 [+0.7, +1.6] | +0.1 [-0.2, +0.3] | +1.8 [+1.1, +2.6] | +0.5 [-0.0, +1.0] |
| KL + margin | tree | 100 | 2.12, -0.09, 5.4 | 91.78 → 91.84 | 82.0 / 92.3 / 95.6 | +1.0 [+0.6, +1.4] | +0.1 [-0.2, +0.3] | +0.9 [+0.3, +1.7] | -0.3 [-0.7, +0.1] |
| KL + margin | all hypernyms | 90 | 2.10, -0.10, 5.5 | 91.75 → 91.86 | 82.0 / 92.4 / 95.6 | +1.0 [+0.5, +1.4] | +0.1 [-0.2, +0.3] | +1.0 [+0.3, +1.7] | -0.2 [-0.6, +0.2] |

- On the margin students the learned (α, β, leak) gains about a point
  at hit@10 over the fixed setting in three of four fits, and is 0.9
  to 1.8 ahead of the hop kernel there. Held-out hit@50, the selection
  measure, barely moves (0.04 to 0.11 points), so the rule kept these
  by a thin margin, and on the tree for margin-only it kept step 0.
  The hit@10 gain is real on test but was not what the rule selected
  for.
- The trajectory on the margin-only tree fit ended at the same place
  as the others (α 2.11, β -0.19, leak 6.7); only the 10-step
  held-out check failed to beat step 0.
- No margin fit cleared the 0.2-point gate, so step 2 ran only for
  KL only.

**Step 2 (per-edge), KL only.**

| Graph, loss | Penalty, kept step | Held-out hit@50 | Test hit@10 / 50 / 120 | Minus none: @10 | Minus fixed: @10 | Minus hop: @10 | @50 | @120 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tree, designated | 0.01, 210 | 88.10 | 71.4 / 87.2 / 93.1 | +1.3 [+0.5, +2.1] | +1.3 [+0.6, +2.0] | -0.2 [-1.1, +0.8] | -0.7 [-1.4, -0.1] | -0.3 [-0.8, +0.2] |
| tree, any | 0.01, 250 | 88.02 | 71.4 / 87.2 / 93.1 | +1.3 [+0.4, +2.1] | +1.3 [+0.6, +2.0] | -0.2 [-1.1, +0.8] | -0.7 [-1.4, -0.1] | -0.4 [-0.9, +0.2] |
| all hypernyms, designated | 0.01, 210 | 88.14 | 71.4 / 87.3 / 93.2 | +1.2 [+0.4, +2.1] | +1.2 [+0.5, +2.0] | -0.2 [-1.1, +0.7] | -0.6 [-1.2, -0.0] | -0.3 [-0.8, +0.3] |
| all hypernyms, any | 0.001, 170 | 88.15 | 71.5 / 87.4 / 93.3 | +1.3 [+0.5, +2.1] | +1.3 [+0.6, +2.1] | -0.2 [-1.1, +0.8] | -0.5 [-1.1, +0.1] | -0.2 [-0.7, +0.3] |

The per-edge network reaches the hop kernel on the KL-only student but
does not pass it. The earlier fit, on items the student had trained
on, was 1.0 [0.1, 1.9] ahead of the hop kernel at hit@10; fitted on
unseen items that lead is gone (-0.2 [-1.1, +0.8]). The students
differ (this one saw 12% fewer items), so the two numbers are not a
controlled pair, but the earlier lead should not be relied on.

**Any-parent loss.** As expected in advance: no visible effect.
On the 52 two-parent items outside training (hit@10 / 50 / 120):

| Student | Setting | Scored on designated parent | Scored on any parent |
| --- | --- | --- | --- |
| KL only | none | 71.5 / 91.2 / 96.2 | 85.4 / 95.4 / 99.6 |
| KL only | hop kernel | 74.6 / 90.4 / 96.9 | 87.3 / 95.4 / 98.8 |
| KL only | per-edge, all hypernyms, designated loss | 75.4 / 93.5 / 99.2 | 90.0 / 96.9 / 99.6 |
| KL only | per-edge, all hypernyms, any loss | 76.2 / 93.8 / 99.2 | 90.0 / 96.9 / 99.6 |
| margin only | none | 85.8 / 94.6 / 96.9 | 96.5 / 99.6 / 100.0 |
| margin only | learned, all hypernyms, either loss | 85.4 / 96.2 / 97.3 | 96.9 / 99.6 / 100.0 |
| KL + margin | none | 83.5 / 94.2 / 96.9 | 95.0 / 98.8 / 99.2 |
| KL + margin | learned, all hypernyms, either loss | 83.8 / 96.9 / 98.8 | 96.2 / 99.2 / 100.0 |

- The loss changes almost nothing: the largest difference between the
  two losses is 0.8 points on 52 items × 5 seeds, far inside the
  noise of a group this small.
- Scoring any parent as correct is still worth 11 to 14 points of
  hit@10 on these items. How the items are scored matters; which of
  the two losses trains the re-ranker does not, at 33 two-parent fit
  items.
- A student-level any-parent loss was not run. That is where the
  effect would be largest, since the student sets the scores the
  re-ranker starts from.

## A fat tail and a background node: plan, written before the run

This section was committed before the run. The results go below it.

**The idea.** The leak may stand for links the tree does not show. If
so, leaked weight should land broadly, on every folder, and recall at
long lists should rise faster than a pure decay allows.

One fact first, because it shapes both checks. In the re-ranker used so
far the leaked weight is not thrown away: the score of a folder *is*
the weight that leaks out there, `g · v`, and the scores sum to 1.
What the tree cannot do is move weight between distant folders.

**Check 1, the shape of the recall curve. No training.** For the fresh
split's three students (five seeds, test split), with no re-ranker,
with the hop kernel at T = 0.5 and with the fixed degree × gloss
re-ranker, the miss rate `1 − hit@k` for k = 1 to 2,048 is fitted, by
least squares at 40 list sizes spaced evenly in log k, to:

- (a) exponential: `A · exp(−k / κ)`;
- (b) exponential plus a uniform part: `A · exp(−k / κ) + B · (1 − k / F)`,
  F = 6,174 folders. B is the share of items whose true folder sits at
  a rank no better than chance, which is what an even floor under
  every folder's score would produce;
- (c) for reference, the log-logistic curve used earlier,
  `1 / (1 + exp(a + b ln k))`, and (d) two exponentials plus the
  uniform part.

Reported: the root-mean-square error of each fit in points, B with a
95% interval from resampling items, and the largest error at 50 and
120 folders.

**Check 2, a background node.** Every folder gets an extra edge of
conductance `b · w_f` to one background node, which has no leak of its
own. Weight reaching it flows back out to all folders in proportion to
`w`. Two choices of w, each scaled to a mean of 1:

- even: w = 1;
- by folder size: w = 1 + the number of student-training items filed
  in the folder.

Stated in advance: **the even variant cannot change any ranking.** With
w = 1 the background node adds the same amount to every folder's
score, and what is left is the grounded re-ranker with leak g + b. This
follows from the Laplacian's rows summing to zero; the script checks it
numerically and the even variant is then not searched. The by-size
variant is not constant and can change rankings. It acts as a prior
toward large folders, spread through the network.

Edges are the fixed degree × gloss form on the tree. Leak g is 1, 3,
10 or 30; b is 0, 0.003, 0.01, 0.03, 0.1, 0.3 or 1. b = 0 is the
grounded version.

**Selection rule.** Per model, the (g, b) with the highest held-out
hit@50, mean over five seeds; and separately the best g at b = 0,
chosen the same way. Both are scored once on the test split, and the
difference between them is reported at hit@10, hit@50 and hit@120 with
paired 95% intervals. The students are the fresh split's fifteen
checkpoints.

### Fat tail and background node: results

Run after the plan above was committed (`b6a6804`), with no change to
it. Fresh split, test items, five seeds.

**Check 1, the curve.** Root-mean-square error of each fit to the miss
rate, in points, over list sizes 1 to 2,048:

| Model | Re-ranker | Miss at 10 / 50 / 120 / 2,048, % | Exponential | Exponential + uniform | Log-logistic | Two exponentials + uniform | Fitted uniform share B, % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KL only | none | 29.7 / 14.2 / 8.6 / 0.4 | 5.60 | 4.06 | 0.75 | 1.17 | 6.7 [5.8, 7.3] |
| KL only | hop kernel | 28.7 / 12.0 / 6.6 / 0.1 | 5.11 | 3.85 | 0.62 | 1.16 | 5.4 [4.9, 6.1] |
| KL only | fixed degree × gloss | 29.6 / 13.5 / 7.6 / 0.1 | 5.34 | 3.99 | 0.72 | 1.16 | 6.0 [5.3, 6.6] |
| margin at 10 only | none | 16.9 / 8.3 / 5.5 / 0.6 | 5.05 | 3.00 | 1.49 | 0.84 | 5.8 [5.1, 6.5] |
| margin at 10 only | hop kernel | 18.7 / 7.6 / 4.3 / 0.3 | 4.33 | 3.03 | 0.67 | 0.84 | 4.5 [3.9, 5.0] |
| margin at 10 only | fixed degree × gloss | 18.0 / 7.4 / 4.5 / 0.3 | 4.31 | 2.86 | 0.73 | 0.88 | 4.6 [4.0, 5.2] |
| KL + margin at 10 | none | 17.7 / 8.6 / 5.4 / 0.5 | 4.94 | 3.29 | 1.20 | 0.84 | 5.4 [4.7, 6.1] |
| KL + margin at 10 | hop kernel | 18.6 / 7.4 / 3.9 / 0.1 | 4.34 | 3.16 | 0.66 | 0.74 | 4.3 [3.7, 4.9] |
| KL + margin at 10 | fixed degree × gloss | 18.9 / 7.6 / 4.3 / 0.1 | 4.32 | 3.08 | 0.58 | 0.87 | 4.4 [3.8, 5.0] |

- **The tail is fat.** A single exponential misses by 4 to 6 points
  for every model and re-ranker. Recall at long lists does rise more
  slowly than one decay rate allows.
- **It is not a flat floor.** Adding the uniform part helps but still
  leaves 3 to 4 points of error, and its fitted share of 4 to 7% is
  contradicted by the data: such a floor would leave 3 to 5% of items
  missed at 2,048 folders, and 0.1 to 0.6% are. The true folder of the
  hard items is ranked far better than chance, just not well.
- **A power-law-like tail fits best.** The two-parameter log-logistic
  curve has the lowest error in seven of nine rows (0.6 to 0.8 points
  with a re-ranker). With four more parameters, two decay rates plus
  a small uniform part does about as well, with time constants near 3
  and 50 to 75 folders. A mixture of scales, not one scale plus chance.
- The re-rankers shorten the tail (the miss at 2,048 falls from about
  0.5% to 0.1 to 0.3%) without changing its shape.

**Check 2, the background node.** The even variant gave the same rank
for every test item as the grounded re-ranker with leak g + b, on all
three models, as predicted. For the by-folder-size variant, held-out
hit@50, %:

| Model | Leak | b = 0 | 0.003 | 0.01 | 0.03 | 0.1 | 0.3 | 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KL only | 3 | 85.9 | 85.9 | 85.8 | 85.5 | 84.3 | 82.3 | 79.8 |
| KL only | 10 | **86.2** | 86.2 | 86.2 | 86.1 | 85.8 | 84.5 | 82.1 |
| margin at 10 only | 3 | **92.2** | 92.2 | 92.2 | 92.2 | 92.0 | 91.2 | 89.0 |
| margin at 10 only | 10 | 92.0 | 92.0 | 92.0 | 92.0 | 91.9 | 91.7 | 90.8 |
| KL + margin at 10 | 3 | **92.3** | 92.3 | 92.3 | 92.2 | 91.8 | 90.8 | 87.9 |
| KL + margin at 10 | 10 | 92.0 | 92.0 | 92.0 | 92.0 | 91.9 | 91.5 | 90.6 |

- **b = 0 was chosen for all three models**, so the selected setting
  is the grounded re-ranker and its test scores are unchanged. Any
  background strength above about 0.03 lowers held-out recall, by up
  to 6 points at b = 1. Leaks 1 and 30 show the same pattern and are
  in `results_background_node.json`.
- So sending leaked weight to a shared node does not help here. Evenly
  it changes nothing. By folder size it pulls rankings toward large
  folders, and that hurts.
- What the curve asks for is something else: a second, longer range
  for part of the items, not weight spread over everything. Two leaks
  mixed, or the per-edge weights already learned, are closer to that.
  Neither was tested for this purpose here; the two-leak mix is the
  next section.

## A two-leak mix: plan, written before the run

This section was committed before the run. The results go below it.

**The idea.** The recall curve fits two ranges, about 3 and 50 to 75
folders, better than one range or a floor. A single leak gives the
re-ranker one range. Two solves on the same network, one with a large
leak (short range) and one with a small leak (long range), give it two:

    score = (1 - w) · short + w · long

Each solve's scores sum to 1, so the mix's do too.

**Setup.** Same network as the fixed degree × gloss re-ranker: the
tree, conductances `(0.1 + s) / sqrt((n1² + n2²) / E[n²])` scaled to
mean 1, no learned weights. Same three fresh-split students
(`--split-seed 1`, five seeds each).

**Search.**

- Leak grid: 0.03, 0.1, 0.3, 1, 3, 10, 30, 100.
- Single leak: the best of the eight on held-out hit@50. The grid is
  wider than the earlier one (1, 3, 10, 30), so the single-leak
  baseline gets the same range as the mix.
- Mix: every pair short > long from the grid, with
  w ∈ {0.1, 0.2, 0.3, 0.5, 0.7, 0.9}.
- **Selection rule:** highest mean held-out hit@50 over the five
  seeds. The mix is chosen only if it beats the best single leak on
  held-out; on a tie the single leak stands.

**Test, once.** hit@10, 50 and 120 for the chosen mix against the
best single leak, the hop kernel at T = 0.5 and no re-ranker, with
paired 95% intervals over test items (1,000 resamples). If no mix is
chosen for a model, its test scores are the single leak's and that is
what is reported.

**The curve.** For each model the miss rate at 1 to 2,048 folders is
refitted with the same four forms as before, for the best single leak
and for the best mix on held-out (the best mix is fitted even where
the rule does not choose it, to show what it does to the tail). The
tail is shorter if the miss at 120 and at 2,048 falls and the fitted
long range shrinks.

**What this cannot show.** The mix weight is one number for all
items. If only some items need the long range, a per-item weight would
be the next step; it is not tried here.

### Two-leak mix: results

`two_leak.py`, fresh split, five seeds per model; numbers in
`results_two_leak.json`. Hits are percent of test items.

**Selection.** Held-out hit@50 chose a mix for all three models, by
0.35 to 0.54 points over the best single leak. Every chosen mix has
w = 0.5 and the long leak at 0.03, the smallest value in the grid, so
the long range may want to be longer still.

| Model | Best single leak (held-out hit@50) | Best mix: short, long, w (held-out hit@50) |
| --- | --- | --- |
| KL only | 10 (86.21) | 30, 0.03, 0.5 (86.62) |
| margin at 10 only | 3 (92.24) | 10, 0.03, 0.5 (92.78) |
| KL + margin at 10 | 3 (92.31) | 30, 0.03, 0.5 (92.66) |

The wider grid did not change the single-leak choice: 10, 3 and 3, as
before.

**Test.** Differences are paired, with 95% intervals.

| Model | Hit | None | Hop kernel | Single leak | Mix | Mix minus single | Mix minus hop | Mix minus none |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KL only | @10 | 70.3 | 71.3 | 70.4 | 70.0 | -0.5 [-0.9, -0.1] | -1.4 [-2.3, -0.4] | -0.4 [-0.9, +0.2] |
| KL only | @50 | 85.8 | 88.0 | 86.5 | 86.6 | +0.1 [-0.2, +0.5] | -1.4 [-2.1, -0.8] | +0.8 [+0.3, +1.4] |
| KL only | @120 | 91.4 | 93.4 | 92.4 | 92.7 | +0.3 [+0.0, +0.7] | -0.6 [-1.1, -0.1] | +1.3 [+0.8, +1.8] |
| margin at 10 only | @10 | 83.1 | 81.3 | 82.0 | 82.8 | +0.8 [+0.4, +1.2] | +1.5 [+0.8, +2.2] | -0.3 [-0.9, +0.3] |
| margin at 10 only | @50 | 91.7 | 92.4 | 92.6 | 93.1 | +0.5 [+0.2, +0.8] | +0.7 [+0.2, +1.1] | +1.4 [+0.9, +1.9] |
| margin at 10 only | @120 | 94.5 | 95.7 | 95.5 | 95.8 | +0.3 [+0.1, +0.6] | +0.1 [-0.3, +0.5] | +1.3 [+0.9, +1.8] |
| KL + margin at 10 | @10 | 82.3 | 81.4 | 81.1 | 82.3 | +1.3 [+0.8, +1.7] | +1.0 [+0.4, +1.7] | +0.1 [-0.4, +0.5] |
| KL + margin at 10 | @50 | 91.4 | 92.6 | 92.4 | 92.8 | +0.4 [+0.2, +0.6] | +0.2 [-0.2, +0.7] | +1.4 [+1.0, +2.0] |
| KL + margin at 10 | @120 | 94.6 | 96.1 | 95.7 | 95.8 | +0.2 [-0.0, +0.4] | -0.2 [-0.5, +0.1] | +1.2 [+0.8, +1.6] |

- On the two margin models the mix beats the single leak at every list
  size, by 0.2 to 1.3 points. The largest gain is at hit@10, where the
  single leak and the hop kernel both cost about a point against no
  re-ranker; the mix gives that back (-0.3 and +0.1, both intervals
  span zero) and keeps the gain at 50 and 120.
- On the margin models the mix is ahead of the hop kernel at hit@10
  (+1.5, +1.0) and level with it at 120.
- On the KL-only model the mix does not help: it is 0.5 behind the
  single leak at hit@10, level at 50, and behind the hop kernel at
  every list size.

**The curve.** Miss rate in percent; ranges in folders from the
two-exponential fit.

| Model | Re-ranker | Miss at 10 / 50 / 120 / 2048 | Short, long range | Log-logistic RMS error, points |
| --- | --- | --- | --- | --- |
| KL only | single leak | 29.6 / 13.5 / 7.6 / 0.1 | 3.7, 66 | 0.72 |
| KL only | mix | 30.0 / 13.4 / 7.3 / 0.1 | 4.0, 68 | 0.82 |
| margin at 10 only | single leak | 18.0 / 7.4 / 4.5 / 0.3 | 3.0, 50 | 0.73 |
| margin at 10 only | mix | 17.2 / 6.9 / 4.2 / 0.2 | 2.8, 48 | 0.73 |
| KL + margin at 10 | single leak | 18.9 / 7.6 / 4.3 / 0.1 | 3.0, 49 | 0.58 |
| KL + margin at 10 | mix | 17.7 / 7.2 / 4.2 / 0.1 | 2.7, 51 | 0.76 |

The tail does not get shorter. The miss at 120 falls by 0.1 to 0.3
points and the fitted long range stays at 48 to 68 folders. The curve
keeps its shape: one exponential is still off by 4 to 5 points and the
log-logistic still fits best or near best. What the mix changes is the
head of the list on the margin models, not the tail.

**Reading.** A second range is worth having for the margin-trained
students, mainly because it stops the re-ranker from costing hit@10.
It does not explain the fat tail: the items found late stay late.
The long leak sitting at the edge of the grid, and one weight for all
items, are the two things left open.

### Two-leak mix, longer long range: plan, written before the run

All three chosen mixes put the long leak at 0.03, the bottom of the
grid. This rerun extends the grid downward and changes nothing else.

- Leak grid: 0.0003, 0.001, 0.003, 0.01, then the earlier eight
  (0.03 to 100). Four new values, so that a choice of 0.001 or 0.003
  would sit inside the grid.
- Same network, students, mix weights, selection rule (held-out
  hit@50, mix only if it beats the best single leak) and test report.
- Reported: whether the long leak still sits at the new edge, and
  whether the miss at 120 and at 2,048 folders falls against the
  0.03 mix above.
- This is a second look at the same test items for the mix. The
  choice is still made on held-out only, but a test difference of a
  few tenths between the two grids should not be read as a finding.

### Two-leak mix, longer long range: results

`two_leak.py --leaks 0.0003 0.001 0.003 0.01 0.03 0.1 0.3 1 3 10 30 100`;
numbers in `results_two_leak_long.json`.

**The long leak no longer sits at the edge.** It is chosen at 0.01,
0.01 and 0.003, with 0.001 and 0.0003 available below. But held-out
hit@50 is flat down there: the new choice beats the 0.03 mix by 0.01
to 0.05 points. The mix wants a long range; how long barely matters.

| Model | Best single leak (held-out hit@50) | Mix: short, long, w (held-out hit@50) | Held-out gain over the 0.03 mix |
| --- | --- | --- | --- |
| KL only | 10 (86.21) | 30, 0.01, 0.5 (86.64) | +0.02 |
| margin at 10 only | 3 (92.24) | 10, 0.01, 0.5 (92.79) | +0.01 |
| KL + margin at 10 | 3 (92.31) | 10, 0.003, 0.5 (92.71) | +0.05 |

**Test.** "0.03 mix" is the mix of the section above.

| Model | Hit | Single leak | 0.03 mix | This mix | This mix minus single | This mix minus hop |
| --- | --- | --- | --- | --- | --- | --- |
| KL only | @10 | 70.4 | 70.0 | 70.5 | +0.1 [-0.3, +0.4] | -0.8 [-1.8, +0.1] |
| KL only | @50 | 86.5 | 86.6 | 86.7 | +0.2 [-0.1, +0.6] | -1.3 [-1.9, -0.7] |
| KL only | @120 | 92.4 | 92.7 | 92.6 | +0.2 [-0.1, +0.6] | -0.7 [-1.2, -0.2] |
| margin at 10 only | @10 | 82.0 | 82.8 | 83.2 | +1.2 [+0.8, +1.6] | +1.9 [+1.2, +2.6] |
| margin at 10 only | @50 | 92.6 | 93.1 | 93.1 | +0.5 [+0.2, +0.8] | +0.7 [+0.3, +1.2] |
| margin at 10 only | @120 | 95.5 | 95.8 | 95.9 | +0.4 [+0.2, +0.7] | +0.2 [-0.2, +0.6] |
| KL + margin at 10 | @10 | 81.1 | 82.3 | 82.7 | +1.6 [+1.2, +2.0] | +1.3 [+0.7, +2.0] |
| KL + margin at 10 | @50 | 92.4 | 92.8 | 92.7 | +0.3 [+0.0, +0.6] | +0.1 [-0.4, +0.5] |
| KL + margin at 10 | @120 | 95.7 | 95.8 | 95.8 | +0.2 [-0.1, +0.4] | -0.2 [-0.5, +0.1] |

- The picture is the same as with the 0.03 mix. On the margin
  students the mix is 1.2 and 1.6 points ahead of the single leak at
  hit@10, and 1.9 and 1.3 ahead of the hop kernel. On KL only it is
  level with the single leak and behind the hop kernel.
- Hit@10 is 0.4 to 0.5 higher than with the 0.03 mix. As the plan
  says, this is a second look at the same test items and a
  difference of that size is not a finding.

**Misses at 120 and 2,048 folders do not fall.**

| Model | Miss at 120, %: single / 0.03 mix / this mix | Miss at 2,048, %: single / 0.03 mix / this mix | Fitted long range, folders: 0.03 mix / this mix |
| --- | --- | --- | --- |
| KL only | 7.6 / 7.3 / 7.4 | 0.1 / 0.1 / 0.1 | 68 / 69 |
| margin at 10 only | 4.5 / 4.2 / 4.1 | 0.3 / 0.2 / 0.2 | 48 / 48 |
| KL + margin at 10 | 4.3 / 4.2 / 4.2 | 0.1 / 0.1 / 0.1 | 51 / 55 |

A longer second range moves the tail by at most 0.1 point. The mix
helps the head of the list on the margin students; the fat tail is
not a matter of the long leak being too short.

## Hop and Laplacian scores as features of one softmax: plan, written before the run

This section was committed before the run. The results go below it.

**The idea.** The re-rankers so far are alternatives: the hop kernel,
one leak, or a mix of two leaks. They need not be. The hop kernel
follows the tree, so it speaks for an item's principal parent. The
leaky network can carry every hypernym edge, so it speaks for the
other parents. A small softmax model can take both as features and
weigh them.

**The model.** The selection (softmax) model of the companion project
auto-search-grammar (`src/traversal/trackg_softmax.py`), re-implemented
here from its definition; no code or data is taken from that
repository. For item i and folder j,

    z_ij = x_ij · w                 no intercept
    P_ij = softmax_j(z_ij)
    loss = mean_i CE(q_i, P_i) + (λ/2) ||w||²,   λ = 0.01

with features standardized over the fit rows and the target q_i
uniform over the item's recorded parent folders (one for most items,
two or more for the multi-parent ones). The loss is convex in w.

**Features**, all logs of scores that are positive and sum to 1 over
folders:

| Feature | What it is |
| --- | --- |
| student | log of the student's probability |
| hop | log of the hop-kernel score at T = 0.5, on the tree |
| laplace | log of the leaky-network score, degree × gloss conductances, one leak |

**Variants.** student + hop; student + laplace; student + hop +
laplace (the one asked for). The first two show what each feature adds
alone.

**Settings searched** for the laplace feature: leak in 0.03, 0.1, 0.3,
1, 3, 10, 30, 100, and the graph, tree or all hypernyms (141 extra
edges). The hop feature has no setting.

**Fit and selection, on held-out items only.** The students have seen
the training items, so their scores there are not what the model will
meet. The held-out items are split in two halves by position:

1. For every setting, fit w on the first half (all five seeds pooled,
   one w per student).
2. **Selection rule:** the setting with the highest hit@50 on the
   second half, per variant. Ties go to the tree, then the larger leak.
3. Refit w on all held-out items at the chosen setting.

**Test, once.** hit@10, 50 and 120 on the designated parent, for the
three variants against no re-ranker, the hop kernel alone, the best
single leak and the two-leak mix (settings from
`results_two_leak.json`), with paired 95% intervals over test items.
Also the 27 two-parent test items, scored on the designated parent and
on any parent; that group is too small for more than a direction.

**Reading the result.** John's bar: a point at hit@10 matters. The
combined model is worth having if it beats the hop kernel and the
two-leak mix at hit@10 with an interval clear of zero, without losing
at 50 and 120. The fitted weights say which feature carries it.

### Hop and Laplacian features in one softmax: results

`softmax_features.py`, fresh split, five seeds per model; numbers in
`results_softmax_features.json`. All fits converged (largest gradient
entry below 3e-8). Hits are percent of test items; differences are
paired with 95% intervals.

**Settings and weights.** Weights are per unit of log score, so 1.0
means "use the score as it is".

| Model | Variant | Laplace setting | Second-half hit@50 | Weights: student, hop, laplace |
| --- | --- | --- | --- | --- |
| KL only | student + hop | - | 86.90 | 0.92, 1.25, - |
| KL only | student + laplace | all hypernyms, leak 10 | 86.07 | 0.94, -, 1.09 |
| KL only | student + hop + laplace | tree, leak 0.03 | 87.44 | 0.78, 1.05, 0.66 |
| margin at 10 only | student + hop | - | 92.78 | 1.15, 1.07, - |
| margin at 10 only | student + laplace | tree, leak 0.03 | 93.10 | 1.47, -, 0.94 |
| margin at 10 only | student + hop + laplace | tree, leak 0.03 | 93.50 | 0.99, 0.81, 0.69 |
| KL + margin at 10 | student + hop | - | 92.58 | 1.01, 1.19, - |
| KL + margin at 10 | student + laplace | tree, leak 0.03 | 92.63 | 1.38, -, 1.01 |
| KL + margin at 10 | student + hop + laplace | all hypernyms, leak 0.03 | 93.12 | 0.88, 0.97, 0.69 |

- With all three features the model keeps all three, at comparable
  weights. Neither graph feature replaces the other.
- Next to the hop feature, the Laplacian feature is chosen at leak
  0.03, the smallest in the grid: the hop kernel covers the short
  range and the network is used for the long one. That is the
  two-leak finding again, with the hop kernel as the short part.
- The all-hypernyms graph is chosen once of three and by 0.04 points;
  the tree is 0.1 point ahead in the other two. The extra edges do
  not show up as a gain.

**Test, combined model (student + hop + laplace) against the rest.**

| Model | Re-ranker | hit@10 | hit@50 | hit@120 | Combined minus this: @10 | @50 | @120 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KL only | none | 70.3 | 85.8 | 91.4 | +1.5 [+0.8, +2.2] | +1.9 [+1.4, +2.5] | +1.8 [+1.3, +2.3] |
| KL only | hop kernel | 71.3 | 88.0 | 93.4 | +0.5 [-0.2, +1.2] | -0.4 [-0.8, +0.0] | -0.1 [-0.5, +0.3] |
| KL only | single leak | 70.4 | 86.5 | 92.4 | +1.4 [+0.7, +2.0] | +1.2 [+0.7, +1.7] | +0.9 [+0.5, +1.2] |
| KL only | two-leak mix | 70.0 | 86.6 | 92.7 | +1.8 [+1.2, +2.4] | +1.0 [+0.7, +1.4] | +0.5 [+0.2, +0.8] |
| KL only | student + hop | 72.0 | 87.4 | 92.7 | -0.2 [-0.6, +0.3] | +0.2 [-0.1, +0.5] | +0.5 [+0.3, +0.8] |
| KL only | student + laplace | 70.3 | 86.2 | 92.1 | +1.5 [+0.8, +2.2] | +1.5 [+1.0, +2.0] | +1.2 [+0.8, +1.6] |
| KL only | **combined** | 71.8 | 87.6 | 93.3 | | | |
| margin at 10 only | none | 83.1 | 91.7 | 94.5 | +0.3 [-0.2, +0.8] | +1.4 [+1.0, +1.8] | +1.2 [+0.8, +1.6] |
| margin at 10 only | hop kernel | 81.3 | 92.4 | 95.7 | +2.1 [+1.5, +2.8] | +0.7 [+0.3, +1.1] | -0.1 [-0.4, +0.2] |
| margin at 10 only | single leak | 82.0 | 92.6 | 95.5 | +1.5 [+1.0, +2.0] | +0.5 [+0.1, +0.8] | +0.2 [-0.1, +0.4] |
| margin at 10 only | two-leak mix | 82.8 | 93.1 | 95.8 | +0.7 [+0.3, +1.1] | -0.0 [-0.4, +0.3] | -0.2 [-0.5, +0.1] |
| margin at 10 only | student + hop | 83.3 | 92.1 | 95.1 | +0.2 [-0.3, +0.6] | +0.9 [+0.7, +1.2] | +0.6 [+0.3, +0.8] |
| margin at 10 only | student + laplace | 83.5 | 92.9 | 95.5 | -0.0 [-0.3, +0.3] | +0.2 [+0.0, +0.4] | +0.2 [-0.0, +0.3] |
| margin at 10 only | **combined** | 83.5 | 93.1 | 95.7 | | | |
| KL + margin at 10 | none | 82.3 | 91.4 | 94.6 | +0.5 [+0.1, +1.0] | +1.6 [+1.1, +2.1] | +1.4 [+1.0, +1.8] |
| KL + margin at 10 | hop kernel | 81.4 | 92.6 | 96.1 | +1.4 [+0.9, +2.0] | +0.3 [-0.0, +0.7] | -0.1 [-0.3, +0.2] |
| KL + margin at 10 | single leak | 81.1 | 92.4 | 95.7 | +1.7 [+1.2, +2.2] | +0.5 [+0.2, +0.8] | +0.3 [+0.0, +0.6] |
| KL + margin at 10 | two-leak mix | 82.3 | 92.8 | 95.8 | +0.5 [+0.1, +0.8] | +0.1 [-0.2, +0.4] | +0.2 [-0.1, +0.4] |
| KL + margin at 10 | student + hop | 82.6 | 92.3 | 95.7 | +0.2 [-0.2, +0.6] | +0.6 [+0.4, +1.0] | +0.3 [+0.2, +0.5] |
| KL + margin at 10 | student + laplace | 82.1 | 92.6 | 95.8 | +0.7 [+0.3, +1.0] | +0.4 [+0.2, +0.6] | +0.2 [+0.1, +0.4] |
| KL + margin at 10 | **combined** | 82.8 | 93.0 | 96.0 | | | |

**Against the bar set in the plan** (beat the hop kernel and the
two-leak mix at hit@10, interval clear of zero, without losing at 50
and 120):

- **Margin students: met.** The combined model is 2.1 and 1.4 points
  ahead of the hop kernel at hit@10, and 0.7 and 0.5 ahead of the
  two-leak mix, with every interval clear of zero. At 50 and 120 it is
  level with the better of the two. Against the two-leak mix the gain
  is under the one point John named.
- **KL only: not met against the hop kernel.** +0.5 [-0.2, +1.2] at
  hit@10 and -0.4 [-0.8, +0.0] at 50. It is well ahead of both leaky
  re-rankers (+1.4 to +1.8 at hit@10).
- **It is the first re-ranker here that does not cost hit@10.** On
  the margin students the hop kernel and the single leak each lose 0.9
  to 1.8 points of hit@10 against no re-ranker. The combined model
  gains 0.3 [-0.2, +0.8] and 0.5 [+0.1, +1.0], and still adds 1.2 to
  1.6 points at 50 and 120.

**What each feature adds.** Fitting a weight already helps: student +
hop beats the hop kernel applied as a fixed kernel at hit@10 on all
three students (72.0 against 71.3, 83.3 against 81.3, 82.6 against
81.4), because the model can keep more of the student's own score.
Adding the Laplacian feature to that changes hit@10 by -0.2 to +0.2
(no interval clear of zero) and adds 0.2 to 0.9 points at 50 and 0.3
to 0.6 at 120. So the hop feature carries the head of the list and
the Laplacian feature the longer lists.

**Two-parent items.** 27 test items, so only a direction. Nothing
here shows the Laplacian feature capturing the other parents: on the
any-parent score at hit@10 the combined model is +3.7 [+0.7, +7.4]
over no re-ranker for KL only and -1.5 and 0.0 for the margin
students, and the all-hypernyms graph was not preferred. With 141
extra edges among 6,174 folders, this tree has little multi-parent
structure to find. That question needs a graph with more of it.

**Limits.** The Laplacian feature's leak sits at the bottom of its
grid (0.03); the longer-range rerun above suggests that going lower
changes little, but it was not rerun here. Weights are fitted on the
held-out items, which also chose the settings and the students'
epochs; the test items were not used for either.

## Why the degree exponent is near 2: plan, written before the run

This section was committed before the run. The results go below it.

**The claim to test.** The learned network's per-hop factor falls as
about n^-2.04 in the degree n. The proposed reason is two factors of
1/n: *splitting* (weight at a parent is shared among its n children)
and *specificity* (the more children a parent has, the less likely it
is that the right folder is one of them at all). Splitting is
arithmetic. Specificity is an empirical claim and has not been
checked.

**What is measured.** The ideal one-hop transfer, read off the data.
For a folder u and a neighbour v,

    T(u → v) = Σ_i p_i(u) · [true_i = v]  /  Σ_i p_i(u)

the share of the student's weight at u that belongs to items whose
true folder is v. Summed over the children of a parent p it is

    S(p) = share of the weight at p whose true folder is one of p's children

and the mean per child is S(p) / n by construction. So the whole
question is the slope of S against ln n, where n is the number of
child folders:

- slope near 0: no specificity effect. Per child the transfer falls as
  n^-1, from splitting alone, and the exponent 2 is not explained
  this way;
- slope near -1: specificity supplies the second factor and the
  per-child transfer falls as n^-2, matching the measured -2.04.

**Data.** The reserve students (`--reserve 2128`) and their 2,128 fit
items, which those students never trained on and which are neither
held-out nor test; five seeds pooled, each of the three students
separately. Student scores on items the student trained on would be
too sharp to show where its weight goes wrong.

**Estimates.**

- Parents with at least 2 child folders, grouped into log-spaced bins
  of n. Per bin, S is pooled (sum of numerators over sum of
  denominators). The slope is from a least-squares line of ln S on
  ln n over bins, weighted by the weight at the parents in the bin,
  with a 95% interval from 1,000 bootstrap resamples of items.
- The same for the upward direction: U(c) = share of the weight at a
  child c whose true folder is c's parent, against the parent's n.
- Per edge, both directions pooled, against the degree form used by
  the network, sqrt((n_u² + n_v²)/2): the slope to set beside -2.04.
- A structure-only version with no student, on the 17,026 training
  items of the fresh split: of the items filed at p or at one of its
  children, the share at the children, against n. This says whether
  large parents hold fewer of their neighbourhood's items in their
  children regardless of any model.

**What this cannot show.** T is a one-hop quantity; the network's
factor is one step of a diffusion, and the two need not have the same
slope even if the story is right. A slope near -1 for S supports the
explanation; it does not prove the network learned it for that reason.

### Why the exponent is near 2: results

`degree_exponent_check.py`, reserve students, 2,128 fit items, five
seeds pooled; numbers in `results_degree_exponent.json`.

**The specificity half of the explanation is not supported.** S does
not fall with n. It rises: the more children a parent has, the larger
the share of the student's weight there that belongs to one of them.

| Child folders n (mean in bin) | 2.0 | 3.7 | 7.3 | 13.4 | 22.4 | 41.2 | 73.5 | 139.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Parents in bin | 436 | 407 | 133 | 52 | 24 | 4 | 2 | 2 |
| KL only: S, % | 2.17 | 4.12 | 6.02 | 6.93 | 10.09 | 15.05 | 10.27 | 15.46 |
| KL only: per child, % | 1.085 | 1.114 | 0.828 | 0.515 | 0.451 | 0.365 | 0.140 | 0.111 |
| margin at 10 only: S, % | 1.16 | 1.90 | 3.05 | 3.84 | 5.77 | 9.22 | 10.67 | 16.37 |
| margin at 10 only: per child, % | 0.579 | 0.514 | 0.420 | 0.286 | 0.258 | 0.223 | 0.145 | 0.117 |
| KL + margin at 10: S, % | 2.02 | 3.68 | 5.83 | 6.32 | 8.39 | 14.57 | 13.01 | 17.25 |
| KL + margin at 10: per child, % | 1.012 | 0.995 | 0.803 | 0.470 | 0.375 | 0.353 | 0.177 | 0.124 |

Slopes against ln n, with 95% intervals over items:

| Student | S, to the children in total | Per child, S / n | U, to the parent | Per edge, against sqrt((n_u² + n_v²)/2) |
| --- | --- | --- | --- | --- |
| KL only | +0.60 [+0.50, +0.72] | -0.40 | +0.30 [+0.22, +0.37] | +0.07 [+0.01, +0.13] |
| margin at 10 only | +0.65 [+0.55, +0.77] | -0.35 | +0.27 [+0.19, +0.35] | -0.08 [-0.13, -0.02] |
| KL + margin at 10 | +0.59 [+0.49, +0.70] | -0.41 | +0.28 [+0.21, +0.35] | -0.07 [-0.13, -0.02] |

- The plan's two readings were a slope of S near 0 (splitting alone,
  per child n^-1) or near -1 (per child n^-2). It is neither: about
  +0.6, so the ideal one-hop transfer per child falls only as about
  n^-0.4.
- Upward, the share that belongs at the parent also rises with the
  parent's n (+0.3).
- Per edge against the network's own degree form the slope is
  between -0.08 and +0.07: essentially flat, against -2.04 for the
  learned per-hop factor.
- Structure alone gives the same direction: of the training items
  filed at a parent or its children, 55% sit in the children at
  n = 2 and 68 to 79% from n = 11 up (slope +0.07).
- The three bins above n = 32 hold 8 parents between them, so the top
  of each row is a handful of folders. The rise is already clear
  below that.

**How this squares with -2.04.** It does not, as an explanation. The
network's degree penalty is far steeper than the share of weight that
truly belongs across an edge. So "splitting times specificity" should
not be given as the reason for the exponent; the exponent stays a
fitted number.

What the measurement does allow, as a conjecture and nothing more: T
is about where weight *belongs on average*, and the re-ranker is
trained on a top-10 margin, which is about *rank*. Weight sent out of
a hub is split among many children, each getting a share too small to
lift the right one and enough in total to disturb its neighbours. The
hub analysis earlier points the same way: the degree form keeps 36 to
80% of the weight on the 167-neighbour folder where the hop kernel
keeps 3%. A penalty that mostly shuts hubs off could be the best
choice for ranking even though it is not the calibrated transfer.
Testing that needs a fit with a calibration loss (cross-entropy)
instead of the margin, to see whether the exponent then falls toward
0.4. That was not run.

## Degree exponent, second check: oversampling of busy folders: plan, written before the run

This section was committed before the run. The results go below it.

**The idea (John's).** A random walk that is not adjusted for folder
size visits a folder in proportion to its degree. If current on the
network does the same, weight piles up on busy folders whether or not
they are relevant. One factor of 1/n would undo that, and splitting
supplies the other: n^-2 without needing busy parents to be less
specific. The first check measured shares per unit of weight already
at a parent, which divides this effect out, so it could not see it.

**What is measured**, on the reserve students and their 2,128 fit
items (five seeds pooled), per folder, binned by the folder's degree n
(its number of neighbours in the tree):

1. **a: where unpenalized weight lands.** The leaky solve with unit
   conductances (no degree penalty) applied to the student's scores;
   the mean weight landing on a folder of degree n, and its slope
   against ln n. Leaks 5 (about the learned value), 1 and 0.1, and the
   student's own scores with no network for reference.
2. **b: where the true folders are.** The share of items whose true
   folder is a given folder of degree n, per folder, and its slope.
   Also on the 17,026 training items, which gives a steadier count.
3. **b - a: the penalty needed** to bring the landed weight back in
   line with where the true folders are, to set beside the measured
   -2.04 per-hop slope and the learned exponent of 2.1 to 2.2.

Slopes are weighted least squares over log-spaced bins of n, weighted
by the number of fit items whose true folder is in the bin, with 95%
intervals from 1,000 bootstrap resamples of items.

**Stated in advance.**

- The operator here, `L + gI` with a symmetric `L`, is not the
  random-walk operator. Its Green's function is symmetric, so a
  uniform source gives exactly uniform scores: by itself it does not
  oversample by degree. Any positive `a` must therefore come from
  where the student's weight starts and how the tree gathers it, not
  from the operator alone. The hypothesis predicts `a` near +1; the
  symmetry argument predicts it nearer the student's own slope.
- The hypothesis needs `b - a` near -2, for example `a` near +1 and
  `b` near -1.

**What this cannot show.** `a` and `b` are totals per folder, not
per-hop factors; a gap of -2 between them would make the story
consistent, not prove the network learned its exponent for that
reason. And the per-folder penalty that fixes a total is not the same
thing as a per-edge conductance exponent.

### Degree exponent, second check: results

`degree_oversampling_check.py`, same students and fit items as the
first check; numbers in `results_degree_oversampling.json`.

**Busy folders are not oversampled. They are undersampled.**

| Degree n (mean in bin) | 1.0 | 2.3 | 4.7 | 8.6 | 16.7 | 30.2 | 56.0 | 123.3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Folders in bin | 4,112 | 1,438 | 407 | 144 | 56 | 12 | 2 | 3 |
| True folder, % of items per folder | 0.010 | 0.016 | 0.035 | 0.061 | 0.109 | 0.192 | 0.470 | 1.050 |
| KL only, student scores: weight per folder, % | 0.015 | 0.017 | 0.023 | 0.027 | 0.036 | 0.039 | 0.048 | 0.052 |
| KL only, unit network, leak 5: weight per folder, % | 0.015 | 0.017 | 0.020 | 0.021 | 0.022 | 0.021 | 0.024 | 0.023 |
| KL only, unit network, leak 5: true share / weight | 0.67 | 0.93 | 1.75 | 2.91 | 4.88 | 9.36 | 19.3 | 45.1 |
| margin only, student scores: weight per folder, % | 0.015 | 0.017 | 0.020 | 0.024 | 0.031 | 0.031 | 0.056 | 0.105 |
| margin only, unit network, leak 5: true share / weight | 0.65 | 0.93 | 1.91 | 3.11 | 5.35 | 10.6 | 24.1 | 50.7 |

Slopes against ln n, with 95% intervals over items:

| | b: true folders | a: student scores | a: unit network, leak 5 | leak 1 | leak 0.1 | b - a at leak 5 |
| --- | --- | --- | --- | --- | --- | --- |
| KL only | +0.90 [+0.87, +0.94] | +0.29 | +0.11 | +0.05 | +0.02 | +0.79 [+0.76, +0.83] |
| margin at 10 only | same | +0.30 | +0.07 | +0.03 | +0.00 | +0.83 [+0.79, +0.87] |
| KL + margin at 10 | same | +0.35 | +0.11 | +0.05 | +0.01 | +0.79 [+0.76, +0.83] |

(b on the 17,026 training items: +0.89. Every a has an interval
narrower than ±0.01.)

- **b is +0.9, not -1.** A folder of degree n is the true folder
  almost in proportion to n. In this tree, folders with many child
  folders also hold many items.
- **a is near 0, not +1.** As stated in advance, the operator is
  symmetric: a uniform source through the unit network gives a slope
  of exactly 0.000 at every leak. The student's own scores have a
  slope of about +0.3, and the unit network *flattens* that toward 0
  (+0.11 at leak 5, +0.02 at leak 0.1). It carries weight away from
  busy folders, not onto them.
- **So b - a is about +0.8, the opposite sign from the -2 the
  hypothesis needs.** After the unit network a folder in the busiest
  bin is the true folder 45 to 50 times more often than its weight
  says. Busy folders need *more* weight, not less.

**What the degree penalty does, then (run after seeing the above, so
not part of the plan).** The same measurement with the degree form
`c ∝ ((n1² + n2²)/E[n²])^(-α/2)` and no gloss term, leak 5:

| Student | a at α = 0 | α = 1 | α = 2 | Student's own a | True share / weight in the busiest bin: α = 0 → 1 → 2 |
| --- | --- | --- | --- | --- | --- |
| KL only | +0.11 | +0.19 | +0.25 | +0.29 | 45 → 29 → 20 |
| margin at 10 only | +0.07 | +0.20 | +0.28 | +0.30 | 51 → 18 → 10 |
| KL + margin at 10 | +0.11 | +0.23 | +0.32 | +0.35 | 44 → 17 → 10 |

The penalty gives busy folders their weight back. With no penalty the
network drains them into their many neighbours; at α = 2 they keep
nearly all of what the student gave them. This fits the earlier hub
analysis (the degree form keeps 36 to 80% of the weight on the
167-neighbour folder, the hop kernel 3%).

**Reading.** Both proposed reasons for the exponent are now ruled
out: busy parents are not less specific (first check), and the network
does not oversample them (this check). What the data supports instead
is that a high exponent *protects* busy folders: they are the right
answer far more often than their weight suggests, and a network
without the penalty leaks that weight away. On this reading the
exponent is not a law with a value of 2. It only has to be large
enough to close the edges at hubs, and beyond that more penalty
changes little. That last part is a guess: whether the fit is flat
above about 2 was not measured.

**What this cannot show**, as planned: these are totals per folder,
not per-hop factors, and the last table was chosen after seeing the
first.

## Is 2 special, and does a folder prior replace the penalty: plan, written before the runs

This section was committed before the runs. The results go below it.

The lead from the last check: the degree penalty protects busy
folders, which are the true folder far more often than their weight
says. If so, (1) recall should stop improving once the exponent is
large enough to close the edges at hubs, and (2) a model that can
favour busy folders directly should need less penalty.

Students and splits: the three fresh-split students
(`--split-seed 1`, five seeds), as for the combined softmax, so the
numbers line up with it.

**Test 1: the exponent fixed at several values.** The leaky re-ranker
`score = g·v` on the tree with

    c ∝ ((n1² + n2²)/E[n²])^(-α/2) · (0.1 + s)^β

for α in 0, 1, 1.5, 2, 2.5, 3, 4. For each α the leak (0.3, 1, 3, 10,
30, 100) and β (0 or 1) are chosen by held-out hit@50, as in the
edge-weight family. Reported per α and student: held-out and test
hit@10, 50 and 120. Flat above about 2 supports the lead; a peak at 2
with a fall on both sides would say 2 is special after all.

**Test 2: a per-folder prior.** In the softmax model (logits linear in
standardized features, cross-entropy to the parent folders, L2 0.01),
the features are the log of the student's score, the log of the leaky
score at exponent α, and optionally a prior:

    prior(f) = log(1 + number of student-training items filed at f)

It is counted on the student's training items only, so it uses no
held-out or test labels. Two arms, each over α in the same seven
values with β = 0 and leak in 1, 3, 10:

- student + laplace(α)
- student + laplace(α) + prior

Weights are fitted on the first half of the held-out items; the second
half gives hit@50 for every (α, leak). **Selection rule:** highest
second-half hit@50 per arm; ties to the smaller α, then the larger
leak. Then refit on all held-out items and score test once. The
question is whether the best α is lower in the arm with the prior, and
whether the second-half curve against α is flatter there.

**Against the current best.** One more model, with nothing searched:
the combined softmax (student + hop + laplace, at the setting it chose
before) with the prior added. It and the two arms' chosen models are
compared on test with the combined softmax, paired, at hit@10, 50 and
120.

**Stated in advance.** The student's own scores already rise with
degree (slope +0.3 against +0.9 for the truth), so a prior has room to
help by itself, whatever it does to the exponent. A gain from the
prior is therefore not, alone, evidence for the lead; the shift in the
best α is.

## Degree exponent, third check: counted per path: plan, written before the run

This section was committed before the run. The results go below it.

**The idea (John's).** The second check counted per folder. But the
data arrives per path: a correction moves weight along a route, and a
folder with n neighbours joins n(n-1)/2 pairs of them, so it lies on
about n² two-hop paths. More edges means more chance of being crossed.
In network terms, parallel paths add conductance: with unit edges the
total conductance through a folder, summed over its neighbour pairs,
grows as about n², and holding that total fixed needs a per-edge
conductance of about n^-2. Statistics taken per folder have to be
corrected for this.

**What is measured**, on the reserve students and their 2,128 unseen
fit items (five seeds):

1. **Routes.** For each item, the route on the tree from the student's
   top folder to the true folder (none if they are the same). Every
   folder strictly between the two is "passed through". A second
   version weights the routes from each of the student's top 10
   folders by their renormalized scores.
2. **Per folder of degree n** (n ≥ 2, log-spaced bins):
   - the raw pass-through rate per folder, and its slope d against
     ln n;
   - the rate divided by n(n-1)/2, the neighbour pairs it joins;
   - the rate divided by the number of all tree routes between two
     folders that pass through it (from the sizes of the pieces the
     tree falls into when the folder is removed);
   - the rate against a shuffled baseline, in which each item's top
     folder is paired with another item's true folder. This says
     whether busy folders are crossed more or less than the layout
     alone would give.
3. **Conductance through a folder.** The series conductance
   c_i c_j / (c_i + c_j) summed over the folder's neighbour pairs,
   against n, for the degree form at α = 0, 1, 2 and 2.2 (no gloss
   term, no leak). This part is arithmetic on the tree, not data: it
   checks that unit edges give about n² and that α = 2 flattens it.

Slopes are weighted least squares over bins with 95% intervals from
1,000 bootstrap resamples of items.

**How the result is to be read, fixed in advance.** The supply of
conductance through a folder with unit edges grows as n². What matters
is how the *demand* grows: d, the slope of the raw pass-through rate.

- d near 2 (rate per neighbour pair flat): corrections cross busy
  folders in proportion to the paths through them. Unit edges already
  supply that, and the path count gives no reason for a penalty.
- d near 0 (rate per neighbour pair falling as n^-2): a busy folder is
  crossed no more often than a small one, although it offers n² times
  the paths. Then the supply has to be cut by n^-2 per pair, which is
  a per-edge exponent of about 2. **This is the outcome that would
  explain the exponent by path counting.**
- In general the per-edge exponent this argument gives is 2 - d.

This reading differs from the one in the request, which took a flat
per-path rate as support. The reason is above: a flat per-path rate
means supply and demand already match.

**What this cannot show.** Routes from the top folder are a stand-in
for where weight has to move; the re-ranker moves all of the student's
weight, not just the top folder's. And a match between 2 - d and the
learned exponent would make the path-counting account consistent with
the data, not prove the fit found its exponent for that reason.

### Degree exponent, third check: results

`degree_path_check.py`, same students and fit items; numbers in
`results_degree_path.json`.

**Busy folders are crossed far more often, as John said, but less than
in proportion to the paths through them.**

| Degree n (mean in bin) | 2.3 | 4.7 | 8.6 | 16.7 | 30.2 | 56.0 | 123.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Folders in bin | 1,438 | 407 | 144 | 56 | 12 | 2 | 3 |
| Neighbour pairs, mean | 2 | 9 | 34 | 136 | 460 | 1,548 | 8,073 |
| KL only: crossings per folder per 1,000 items | 0.20 | 1.22 | 3.64 | 8.09 | 16.4 | 35.4 | 62.2 |
| KL only: the same with shuffled targets | 0.52 | 6.26 | 11.8 | 43.2 | 71.5 | 117 | 183 |
| margin only: crossings per folder per 1,000 items | 0.21 | 1.62 | 3.75 | 10.6 | 19.3 | 36.7 | 56.5 |

Slopes against ln n, routes from the top folder (the top-10 weighted
version agrees to within 0.02):

| Student | d: raw rate per folder | Per neighbour pair | Per tree route through the folder | Against shuffled targets |
| --- | --- | --- | --- | --- |
| KL only | +1.42 [+1.39, +1.44] | -0.71 [-0.74, -0.69] | +0.06 [+0.04, +0.08] | -0.02 [-0.04, +0.01] |
| margin at 10 only | +1.40 [+1.38, +1.42] | -0.73 [-0.75, -0.71] | +0.03 [+0.01, +0.05] | -0.02 [-0.04, +0.00] |
| KL + margin at 10 | +1.41 [+1.38, +1.43] | -0.73 [-0.75, -0.70] | +0.02 [-0.01, +0.04] | -0.04 [-0.06, -0.02] |

- **d is +1.4**, between the two outcomes named in the plan (0 and 2).
  A folder with ten times the neighbours is crossed about 25 times as
  often. Per-folder statistics do hide this, which is what the second
  check missed.
- **The paths through a folder grow faster than the crossings.**
  Neighbour pairs grow as n^2.28 on this tree, crossings as n^1.41, so
  per pair the rate falls as about n^-0.72 to n^-0.87 (the first is
  the fitted slope, the second the difference of the two slopes).
- **Crossings follow the tree's own route count almost exactly**
  (slope +0.02 to +0.06 per tree route) and have the same shape as the
  shuffled baseline. Real corrections cross each folder about a third
  as often as shuffled ones, because they are shorter, but the
  dependence on degree is the same. So how often a folder is crossed
  is a property of where it sits in the tree, not of what the student
  gets wrong.

**By the rule fixed in the plan**, the per-edge exponent that path
counting gives is 2 - d, about **0.6**: a penalty, in the direction
John argued, but not 2.

**Conductance through a folder** (arithmetic on the tree): the series
conductance summed over a folder's neighbour pairs, slope against
ln n.

| α | 0 (unit edges) | 1 | 2 | 2.2 |
| --- | --- | --- | --- | --- |
| Slope of the total through-conductance | +2.28 | +1.66 | +0.98 | +0.84 |
| Crossings, for comparison | +1.41 | | | |

- With unit edges the conductance through a folder does grow as about
  n², as the framing says (+2.28).
- The degree form at α = 2 does **not** make it flat (+0.98). Each
  unit of α lowers the slope by about 0.65, not 1, because an edge's
  term uses both ends' degrees and a small folder next to a busy one
  is penalized too. (The same effect was seen earlier: fitted against
  one end's degree, the learned network's slope is about -0.95.)

**A refinement made after seeing these numbers, so a lead and not a
planned result.** Matching supply to demand means bringing the
through-conductance slope from +2.28 down to the crossings' +1.41.
At 0.65 per unit of α that takes α of about 1.3. So path counting
accounts for a penalty of roughly 1.3 in the units the network is
fitted in, against the 2.0 to 2.2 it learns: about two thirds of it.
The rest is not explained by this.

**Where the three checks leave the exponent.**

| Proposed reason | Predicts | Measured | Verdict |
| --- | --- | --- | --- |
| Busy parents are less specific | share to children falls as n^-1 | rises as n^+0.6 | ruled out |
| Per folder, busy folders collect too much weight | weight rises as n^+1 | flat; they are under-weighted | ruled out per folder |
| Per path, busy folders offer n² routes | crossings flat in n | crossings rise as n^+1.4 | holds in part: explains α of about 0.6 (as planned) to 1.3 (refined), not 2 |

**What this cannot show**, as planned: routes from the top folder
stand in for where weight has to move, the leak is left out of the
conductance arithmetic, and agreement would not prove the fit found
its exponent for this reason.

### Is 2 special, and does a folder prior replace the penalty: results

`exponent_and_prior.py`, fresh split, five seeds per student; numbers
in `results_exponent_and_prior.json`. Two of the three runs were
killed for memory at the last step and rerun one at a time from the
logged search values (`--resume`); the numbers are not affected.

**Test 1: the exponent fixed.** Leak and gloss exponent chosen on
held-out hit@50 for each α. Held-out and test hit@10 / 50 / 120, %.

| α | KL only: β, leak | held-out | test | margin at 10 only: β, leak | held-out | test | KL + margin at 10: β, leak | held-out | test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1, 100 | 69.9 / 85.4 / 91.1 | 69.5 / 85.5 / 91.6 | 1, 30 | 81.1 / 91.3 / 94.2 | 82.3 / 91.8 / 94.9 | 1, 100 | 81.4 / 91.3 / 94.4 | 82.0 / 91.5 / 94.8 |
| 1 | 1, 10 | 70.9 / 86.2 / 91.8 | 70.4 / 86.5 / 92.4 | 1, 3 | 81.2 / 92.2 / 95.2 | 82.0 / 92.6 / 95.5 | 1, 3 | 80.6 / 92.3 / 95.1 | 81.1 / 92.4 / 95.7 |
| 1.5 | 1, 3 | 71.1 / 86.4 / 92.0 | 70.3 / 86.8 / 92.7 | 0, 3 | 81.7 / 92.4 / 95.2 | 82.3 / 92.8 / 95.5 | 1, 3 | 81.3 / 92.3 / 95.2 | 81.9 / 92.5 / 95.7 |
| 2 | 0, 3 | 71.3 / 86.5 / 92.1 | 70.1 / 86.9 / 92.6 | 0, 3 | 82.0 / 92.5 / 95.2 | 82.6 / 92.9 / 95.5 | 1, 1 | 80.5 / 92.4 / 95.3 | 80.7 / 92.4 / 95.7 |
| 2.5 | 1, 1 | 70.8 / 86.5 / 92.2 | 69.8 / 86.9 / 92.6 | 0, 1 | 81.3 / 92.4 / 95.2 | 81.7 / 92.8 / 95.3 | 1, 1 | 81.0 / 92.3 / 95.2 | 81.4 / 92.5 / 95.7 |
| 3 | 1, 1 | 70.9 / 86.5 / 92.1 | 70.3 / 86.8 / 92.4 | 1, 0.3 | 80.3 / 92.4 / 95.2 | 80.9 / 92.6 / 95.2 | 0, 1 | 80.9 / 92.2 / 95.3 | 81.5 / 92.3 / 95.6 |
| 4 | 1, 1 | 71.2 / 86.4 / 91.9 | 70.4 / 86.6 / 92.3 | 0, 0.3 | 80.8 / 92.3 / 95.1 | 81.5 / 92.7 / 95.3 | 1, 0.3 | 80.6 / 92.0 / 95.1 | 80.9 / 92.3 / 95.5 |
| none | | 71.0 / 85.4 / 91.0 | 70.3 / 85.8 / 91.4 | | 82.0 / 91.1 / 93.8 | 83.1 / 91.7 / 94.5 | | 81.6 / 91.2 / 94.2 | 82.3 / 91.4 / 94.6 |

- **A penalty is needed.** At α = 0 the best the search can do is a
  very large leak (30 to 100), which barely moves anything: no gain at
  hit@50. From α = 1 up the gain at hit@50 is 0.7 to 1.2 points.
- **Above about 1.5 it is flat.** Between α = 1.5 and 4, hit@50 and
  hit@120 move by 0.1 to 0.4 points on held-out and on test. 2 is not
  a special value; it sits on a plateau.
- **Hit@10 jumps around** between neighbouring α (for example 80.7 to
  82.6 for the margin students) with no pattern, because each α also
  picks a different leak and gloss setting. Nothing here shows a peak
  at 2.
- The chosen leak falls as α rises (10 → 3 → 1 → 0.3). A higher
  exponent closes edges, and the fit opens the rest by lowering the
  leak. At α = 3 and 4 the leak reached 0.3, the bottom of its grid.

**Test 2: a per-folder prior.** Second-half held-out hit@50, %, by α
(best of three leaks), for the softmax model without and with the
prior `log(1 + training items at the folder)`:

| Student | Arm | α = 0 | α = 1 | α = 1.5 | α = 2 | α = 2.5 | α = 3 | α = 4 | Chosen α |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KL only | no prior | 85.60 | 86.09 | 86.24 | 86.37 | 86.45 | 86.56 | 86.43 | 3 |
| KL only | with prior | 87.41 | 87.27 | 87.37 | 87.37 | 87.22 | 87.07 | 86.84 | 0 |
| margin at 10 only | no prior | 92.42 | 92.63 | 92.76 | 92.88 | 92.76 | 92.71 | 92.44 | 2 |
| margin at 10 only | with prior | 93.50 | 93.46 | 93.38 | 93.12 | 92.91 | 92.82 | 92.50 | 0 |
| KL + margin at 10 | no prior | 92.27 | 92.59 | 92.84 | 92.86 | 92.74 | 92.73 | 92.58 | 2 |
| KL + margin at 10 | with prior | 92.84 | 92.88 | 92.84 | 92.86 | 92.89 | 92.80 | 92.65 | 2.5 |

- **Without the prior the model wants a penalty.** α = 0 is 0.5 to
  1.0 points below the best, and the best is at 2 to 3.
- **With the prior it no longer does.** The chosen α drops to 0 for
  two students. For the third (KL + margin) the rule picks 2.5, but
  the whole row from 0 to 3 lies within 0.09 points, so α = 0 costs
  0.05. In all three the curve against α goes flat once the prior is
  there.
- That is the shift named in the plan as the evidence. The edge
  penalty was doing a prior's job: keeping weight on busy folders,
  which are the true folder more often than their weight says.
- The prior's fitted weight is 0.24 to 0.68 per unit of
  log(1 + count).

**Test, against the combined softmax** (student + hop + laplace).
Differences are paired with 95% intervals.

| Student | Model | hit@10 / 50 / 120 | Minus combined: @10 | @50 | @120 |
| --- | --- | --- | --- | --- | --- |
| KL only | student + prior | 70.9 / 86.0 / 91.7 | -0.9 [-1.9, -0.1] | -1.6 [-2.3, -0.9] | -1.6 [-2.2, -1.0] |
| KL only | student + laplace(α) | 70.6 / 86.9 / 92.4 | -1.2 [-1.8, -0.5] | -0.8 [-1.2, -0.3] | -0.8 [-1.2, -0.5] |
| KL only | student + laplace(α) + prior | 72.2 / 87.6 / 93.1 | +0.5 [-0.3, +1.3] | -0.0 [-0.6, +0.6] | -0.1 [-0.6, +0.3] |
| KL only | combined | 71.8 / 87.6 / 93.3 |  | |  |
| KL only | **combined + prior** | 72.6 / 87.9 / 93.5 | +0.8 [+0.1, +1.5] | +0.3 [-0.3, +0.8] | +0.2 [-0.1, +0.6] |
| margin at 10 only | student + prior | 83.4 / 91.7 / 94.7 | -0.1 [-0.7, +0.6] | -1.3 [-1.8, -0.9] | -1.0 [-1.4, -0.6] |
| margin at 10 only | student + laplace(α) | 83.3 / 92.4 / 95.3 | -0.2 [-0.6, +0.2] | -0.7 [-1.0, -0.4] | -0.4 [-0.6, -0.2] |
| margin at 10 only | student + laplace(α) + prior | 83.6 / 92.6 / 95.4 | +0.1 [-0.5, +0.8] | -0.5 [-0.9, -0.1] | -0.3 [-0.6, +0.0] |
| margin at 10 only | combined | 83.5 / 93.1 / 95.7 |  | |  |
| margin at 10 only | **combined + prior** | 84.1 / 93.1 / 96.1 | +0.7 [+0.1, +1.3] | +0.0 [-0.3, +0.4] | +0.4 [+0.1, +0.7] |
| KL + margin at 10 | student + prior | 82.4 / 91.3 / 94.6 | -0.4 [-1.0, +0.2] | -1.6 [-2.1, -1.2] | -1.4 [-1.8, -0.9] |
| KL + margin at 10 | student + laplace(α) | 82.4 / 92.3 / 95.5 | -0.5 [-0.9, -0.0] | -0.7 [-0.9, -0.4] | -0.5 [-0.7, -0.3] |
| KL + margin at 10 | student + laplace(α) + prior | 82.9 / 92.4 / 95.6 | +0.1 [-0.4, +0.6] | -0.5 [-0.8, -0.2] | -0.4 [-0.7, -0.2] |
| KL + margin at 10 | combined | 82.8 / 93.0 / 96.0 |  | |  |
| KL + margin at 10 | **combined + prior** | 82.9 / 93.0 / 96.0 | +0.1 [-0.4, +0.5] | +0.1 [-0.3, +0.4] | +0.0 [-0.2, +0.3] |

- **Adding the prior to the combined model helps two students at
  hit@10**: +0.8 [+0.1, +1.5] for KL only and +0.7 [+0.1, +1.3] for
  margin only, with nothing lost at 50 or 120. For KL + margin it
  changes nothing (+0.1). Nothing was searched for this model, so
  these are clean test comparisons.
- The prior alone, with no graph feature, does not do it: student +
  prior is 1.3 to 1.6 points behind the combined model at hit@50.
  The graph features are still needed; the prior only takes over the
  part the degree penalty was doing.
- As the plan said, the gain from the prior is not itself the
  evidence about the exponent; the flat curve against α is.

**What this settles.** The exponent of about 2 is not a law. A
penalty of 1.5 or more is enough, anything above that is the same,
and with a folder prior in the model even 0 is enough. Path counting
(third check) explains why some penalty is right; the rest of the
learned value was standing in for a missing prior.

## A leak that grows with degree: plan, written before the run

This section was committed before the run. The results go below it.

**The idea (John's).** The folders form a tree, so each pair has one
route and path counting explains only 0.6 to 1.3 of the degree
exponent. Something else has to supply the rest. If the leak stands
for links the tree does not show, a folder with more visible
neighbours probably has more hidden ones, and its leak should be
larger:

    leak(f) = λ · n_f^γ / mean(n^γ)        (mean leak λ)

A larger leak at a busy folder lowers the factor c / (leak + Σc) for
every hop into it, so γ adds to the effective penalty without changing
the edges.

**Setup.** The leaky re-ranker on the tree, `(L(c) + diag(leak)) v = q`,
`score = leak · v`, with the degree form for the edges and no gloss
term (training set it to about 0). The three fresh-split students,
five seeds. As for the edge-weight family, settings are searched on a
grid and chosen by held-out hit@50.

- α in 0, 0.6, 1, 1.3, 2 (0.6 and 1.3 are the path-count values)
- γ in -1, 0, 0.5, 1, 1.5, 2 (γ = 0 is the uniform leak used so far)
- λ in 0.3, 1, 3, 10, 30

**Reported, per student.**

- The chosen (α, γ, λ) over the whole grid, and the best with γ = 0
  (the fixed-leak network).
- For α fixed at 0.6 and at 1.3, the best γ and how much it gains over
  γ = 0.
- Held-out hit@50 as a table over α and γ (best λ in each cell), to
  show whether α and γ trade off against each other.
- The effective per-hop slope of the chosen network against
  ln sqrt(n_u² + n_w²), measured as for the -2.04 figure.
- Test hit@10, 50 and 120 for the chosen setting, paired against no
  re-ranker and against the best γ = 0 setting. The combined softmax's
  test scores are quoted beside them from its own run.

**Reading, fixed in advance.** The idea is supported if, with γ free,
the best α falls from about 2 toward 0.6 to 1.3 at no loss of recall,
and the effective slope stays near -2. It is not supported if the best
γ is 0, or if γ helps equally at every α.

**One thing to keep apart.** In this model the score of a folder is
the current that leaks out *there*, so a larger leak at busy folders
also makes them better places to land. That is a prior toward busy
folders, which the last check showed is wanted. A gain from γ > 0
could therefore come from the prior effect and not from the penalty on
hops. The effective slope and the table over α and γ are there to tell
the two apart: a prior effect helps at every α, a penalty effect
replaces α.

### A leak that grows with degree: results

`degree_leak.py`, fresh split, five seeds per student; numbers in
`results_degree_leak.json`.

**Held-out hit@50, %, by α and γ** (best mean leak in each cell):

| Student | α | γ = -1 | 0 | 0.5 | 1 | 1.5 | 2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KL only | 0 | 75.80 | 84.05 | **88.36** | 87.27 | 86.88 | 85.59 |
| KL only | 0.6 | 78.07 | 85.54 | 87.97 | 87.21 | 86.69 | 85.64 |
| KL only | 1.3 | 80.68 | 86.28 | 87.71 | 87.02 | 86.28 | 85.51 |
| KL only | 2 | 84.87 | 86.48 | 87.05 | 86.51 | 86.04 | 85.14 |
| margin only | 0 | 82.85 | 91.11 | **93.35** | 92.23 | 91.95 | 90.71 |
| margin only | 0.6 | 84.53 | 91.81 | 93.34 | 92.59 | 92.30 | 91.64 |
| margin only | 1.3 | 89.61 | 92.34 | 93.18 | 92.67 | 92.23 | 91.80 |
| margin only | 2 | 91.42 | 92.45 | 92.96 | 92.58 | 92.09 | 91.85 |
| KL + margin | 0 | 82.57 | 91.15 | 93.10 | 92.19 | 91.98 | 90.91 |
| KL + margin | 0.6 | 84.91 | 91.87 | **93.14** | 92.27 | 91.98 | 91.29 |
| KL + margin | 1.3 | 89.32 | 92.24 | 93.06 | 92.37 | 92.00 | 91.66 |
| KL + margin | 2 | 91.66 | 92.24 | 92.79 | 92.18 | 91.74 | 91.53 |

(α = 1 is in the result file; it lies between its neighbours.)

- **γ = 0.5 is best in every row, for every student.** A leak that
  grows as the square root of the degree beats the uniform leak at
  every edge exponent, by 0.5 to 4.3 points of held-out hit@50.
- **With it, the edge exponent falls to 0 to 0.6.** With a uniform
  leak the best α is 1.3 to 2; with γ = 0.5 it is 0, 0 and 0.6, and
  the more edge penalty is added the worse it gets. The two do trade
  off: the gain from γ is 4.3 points at α = 0 and 0.6 at α = 2 (KL
  only).
- **A leak that shrinks with degree (γ = -1) is worse**, by 0.6 to
  8 points; least where a steep edge penalty already protects busy
  folders.
- γ was searched in steps of 0.5, so "0.5" means between 0 and 1. The
  mean leak chosen is 1 throughout.

**Chosen settings and test.** Differences are paired with 95%
intervals; the combined softmax is quoted from its own run, unpaired.

| Student | Setting | α, γ, mean leak | Per-hop slope | Test hit@10 / 50 / 120 | Minus none: @10 | @50 | @120 | Minus best uniform leak: @10 | @50 | @120 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KL only | best uniform leak | 2, 0, 3 | -1.82 | 70.1 / 86.9 / 92.6 | -0.2 [-0.8, +0.5] | +1.1 [+0.6, +1.7] | +1.1 [+0.7, +1.6] | | | |
| KL only | **chosen** | 0, 0.5, 1 | -0.45 | 72.3 / 88.7 / 93.8 | +2.0 [+0.9, +3.0] | +3.0 [+2.1, +3.9] | +2.3 [+1.6, +3.1] | +2.1 [+1.2, +3.1] | +1.9 [+1.1, +2.6] | +1.2 [+0.6, +1.8] |
| KL only | combined softmax | | | 71.8 / 87.6 / 93.3 | | | | | | |
| margin only | best uniform leak | 2, 0, 3 | -1.82 | 82.6 / 92.9 / 95.5 | -0.5 [-1.1, +0.1] | +1.2 [+0.7, +1.7] | +1.0 [+0.6, +1.5] | | | |
| margin only | **chosen** | 0, 0.5, 1 | -0.45 | 83.3 / 93.3 / 96.4 | +0.1 [-0.6, +0.9] | +1.6 [+1.0, +2.2] | +1.9 [+1.3, +2.5] | +0.6 [-0.0, +1.3] | +0.4 [-0.0, +0.8] | +0.9 [+0.4, +1.3] |
| margin only | combined softmax | | | 83.5 / 93.1 / 95.7 | | | | | | |
| KL + margin | best uniform leak | 1.3, 0, 3 | -1.21 | 81.2 / 92.4 / 95.7 | -1.1 [-1.7, -0.5] | +1.0 [+0.4, +1.5] | +1.0 [+0.6, +1.5] | | | |
| KL + margin | **chosen** | 0.6, 0.5, 1 | -0.79 | 82.2 / 93.2 / 96.1 | -0.0 [-0.8, +0.7] | +1.8 [+1.1, +2.5] | +1.4 [+0.9, +2.0] | +1.1 [+0.4, +1.8] | +0.8 [+0.3, +1.3] | +0.4 [+0.1, +0.8] |
| KL + margin | combined softmax | | | 82.8 / 93.0 / 96.0 | | | | | | |

With α fixed at the path-count values and γ free, γ = 0.5 is chosen
both times for every student. Test gain over the uniform leak at the
same α, hit@10 / 50 / 120: at α = 0.6, +2.4 / +2.7 / +1.8 (KL only),
+1.4 / +1.1 / +0.9 (margin only), +1.2 / +1.1 / +0.6 (KL + margin);
at α = 1.3, +0.9 / +1.5 / +1.2, +1.1 / +0.5 / +0.4, +1.1 / +0.6 /
+0.3.

- **One leaky solve with a degree leak is now level with the combined
  softmax**, and ahead of it on the KL-only student (72.3 / 88.7 /
  93.8 against 71.8 / 87.6 / 93.3) and at hit@120 on all three. It has
  three numbers, no learned weights and no hop kernel. The comparison
  with the combined softmax is unpaired, so read differences of a few
  tenths as level.
- It no longer costs hit@10 on the margin students (+0.1, -0.0
  against no re-ranker, where the uniform leak costs 0.5 to 1.1).

**Against the reading fixed in the plan.** The plan asked for two
things: the best α falling toward 0.6 to 1.3 with γ free, and the
effective per-hop slope staying near -2.

- The first happened, and more: α falls to 0 to 0.6.
- The second did not. The effective slope of the chosen networks is
  -0.45 and -0.79, not -2. So γ does not rebuild a penalty of 2 by
  another route. The network that works best simply has a much weaker
  penalty on hops.
- And γ helps at every α, which the plan named as the mark of the
  prior effect: a larger leak at a busy folder makes it a better place
  for weight to land.

So the idea is supported in its outcome (a degree-dependent leak is
right, and it replaces most of the edge penalty) but not in its
mechanism as proposed. The leak is not adding to the hop penalty to
make up 2. It is supplying the pull toward busy folders that the
exponent of 2 was standing in for. What is left on the hops, 0.45 to
0.8, is inside the 0.6 to 1.3 that path counting accounts for.

**Where the exponent question ends.**

| Piece | Size | Source |
| --- | --- | --- |
| Penalty per hop that the data supports | about 0.5 to 0.8 | effective slope of the best network; path counting gives 0.6 to 1.3 |
| Pull toward busy folders | leak growing as about n^0.5, or a folder prior | busy folders are the true folder as n^0.9, the student gives them n^0.3 |
| The learned exponent of 2.0 to 2.2 | not a separate effect | with a uniform leak and no prior, a steep edge penalty was the only way to keep weight on busy folders |

**Limits.** γ on a coarse grid; the mean leak chosen (1) is inside its
grid. The degree leak and the folder prior were not combined, and the
degree leak was not put into the combined softmax. Both are the
obvious next runs.

## Degree leak against a degree prior with no diffusion: plan, written before the run

This section was committed before the run. The results go below it.

**Why (dot's point).** A degree-dependent leak changes two things at
once: how far scores travel and where they land. Even a uniform leak
stops weight at busy folders differently, since the chance of stopping
on a visit is g / (g + D) and D is larger there. The clean comparison
is a prior with no diffusion at all:

    score(f) = q(f) · n_f^γ,   renormalized

using the same degree factor as the leak. If that alone gets most of
the gain, rewarding busy folders explains more than changing the
routes does. If the network still wins, the propagation itself is
worth studying.

**Arms**, on the same saved predictions of the three fresh-split
students (five seeds):

| Arm | Score |
| --- | --- |
| none | the student's scores |
| prior only | q · n^γ |
| uniform leak | the best uniform-leak network from the degree-leak run |
| uniform leak, then prior | that network's scores · n^γ |
| degree leak | the chosen degree-leak network from that run |

γ for the two prior arms is searched over -1, 0, 0.25, 0.5, 0.75, 1,
1.5, 2 and chosen by held-out hit@50, each arm separately. The two
network arms keep the settings already chosen on held-out; nothing
about them is re-searched.

The fourth arm is added because it separates the two effects
directly: it has the uniform network's routes and a prior on where
weight lands. If it matches the degree leak, the leak's gain is all in
the landing.

**Measures, on test.** Hit@10, 50 and 120, and the list size for 90%
reliable recall (the smallest N whose lower 95% bound on recall, from
1,000 resamples of items, reaches 90%). Differences at hit@10 are
paired against the degree leak. Held-out hit@50 is reported as the
selection measure only.

**How it is called, fixed in advance.** By hit@10 and the reliable
list size, as dot asked:

- the prior alone gets most of the gain if it recovers at least two
  thirds of the degree leak's gain over the uniform leak at hit@10 and
  its reliable list is within 10% of the degree leak's;
- the network still wins if the degree leak beats *both* prior arms at
  hit@10 with an interval clear of zero, or has a reliable list more
  than 10% shorter than both.

Anything between is reported as mixed. The margin-student default is
not changed on the strength of the KL-only held-out result alone.

### Degree leak against a degree prior: results

`degree_prior_vs_leak.py`, fresh split, five seeds per student;
numbers in `results_degree_prior_vs_leak.json`. Both prior arms chose
γ = 0.25 for every student (held-out hit@50 falls quickly above 0.5).

| Student | Arm | Held-out hit@50 | Test hit@10 / 50 / 120 | Reliable 90% list | Minus degree leak at hit@10 |
| --- | --- | --- | --- | --- | --- |
| KL only | none | 85.40 | 70.3 / 85.8 / 91.4 | 114 | -2.0 [-3.0, -0.9] |
| KL only | prior only | 85.76 | 70.2 / 86.0 / 91.9 | 104 | -2.1 [-3.1, -1.3] |
| KL only | uniform leak | 86.48 | 70.1 / 86.9 / 92.6 | 92 | -2.1 [-3.1, -1.2] |
| KL only | uniform leak, then prior | 87.42 | 71.6 / 87.9 / 93.2 | 83 | -0.7 [-1.5, +0.0] |
| KL only | degree leak | 88.36 | 72.3 / 88.7 / 93.8 | 73 | |
| margin only | none | 91.05 | 83.1 / 91.7 / 94.5 | 44 | -0.1 [-0.9, +0.6] |
| margin only | prior only | 91.24 | 83.5 / 91.8 / 94.8 | 41 | +0.2 [-0.5, +1.0] |
| margin only | uniform leak | 92.45 | 82.6 / 92.9 / 95.5 | 34 | -0.6 [-1.3, +0.0] |
| margin only | uniform leak, then prior | 92.91 | 83.8 / 93.1 / 96.0 | 31 | +0.5 [-0.1, +1.1] |
| margin only | degree leak | 93.35 | 83.3 / 93.3 / 96.4 | 31 | |
| KL + margin | none | 91.23 | 82.3 / 91.4 / 94.6 | 48 | +0.0 [-0.7, +0.8] |
| KL + margin | prior only | 91.29 | 81.9 / 91.4 / 94.9 | 48 | -0.3 [-1.0, +0.4] |
| KL + margin | uniform leak | 92.24 | 81.2 / 92.4 / 95.7 | 39 | -1.1 [-1.8, -0.4] |
| KL + margin | uniform leak, then prior | 92.92 | 82.9 / 93.0 / 96.0 | 34 | +0.7 [+0.2, +1.1] |
| KL + margin | degree leak | 93.14 | 82.2 / 93.2 / 96.1 | 34 | |

**Called by the rule fixed in the plan** (hit@10 and the reliable
list):

- **The prior alone does not get most of the gain.** With no
  diffusion it shortens the reliable list by 0 to 10 folders, where
  the degree leak shortens it by 13 to 41. On KL only it recovers 1%
  of the degree leak's hit@10 gain. Its list is 32 to 42% longer than
  the degree leak's, far outside the 10% in the rule. Rewarding busy
  folders is not enough without the routes.
- **KL only: the network still wins.** Its reliable list is 73
  folders against 83 for the uniform leak with a prior and 104 for
  the prior alone, more than 10% shorter than both. At hit@10 it is
  ahead of the uniform leak with a prior by 0.7 [-0.0, +1.5], and at
  hit@50 by 0.8 [0.2, 1.3].
- **Margin students: the gain is in the landing, as dot suspected.**
  A uniform leak followed by the prior matches the degree leak on the
  reliable list (31 and 31, 34 and 34) and is level or ahead at
  hit@10 (+0.5 [-0.1, +1.1] and +0.7 [+0.2, +1.1]). The degree leak
  keeps 0.2 to 0.4 points at hit@50 and 120, within or near the
  intervals.

**Reading.** Two separate things are needed, and they are separable:

1. *Routes.* Some diffusion on the tree. Without it nothing here
   moves the reliable list much.
2. *Landing.* A mild pull toward busy folders, about n^0.25 applied
   to the scores, or n^0.5 in the leak.

For the margin-trained students, changing the routes by making the
leak depend on degree adds nothing beyond the landing effect. For the
KL-only student it adds a little (10 folders of reliable list). So
the degree leak is not evidence that leakage supplies a missing
degree exponent on the hops; on the students that matter it is a
prior written into the leak.

**Default for the margin students.** Unchanged in kind: a leaky solve
is still the re-ranker. The uniform leak with a degree prior and the
degree leak both improve on the plain uniform leak (reliable list 34
→ 31 and 39 → 34; hit@10 +0.6 to +1.7). Which of the two to prefer is
not decided by this run; the prior form is easier to reason about
because it leaves the routes alone.

## Is the degree prior correcting a base rate: plan, written before the run

This section was committed before the run. The results go below it.

**Why (dot's caution).** The readout `log(score) + γ log(degree)` with
γ = 0.25 was chosen by held-out hit@50. The student's scores may
already favour busy folders, so until it is shown to correct a real
base rate the term is a learned adjustment, not a prior in the proper
sense.

**What is measured**, on the three fresh-split students (five seeds)
and their held-out items, which are the items γ was chosen on. Test
items are reported beside them as a check.

Per folder, binned by degree n as in the second degree check, and as
slopes against ln n weighted by the number of true folders in the bin:

- **b:** how often a folder of degree n is the true folder.
- **a(student):** the mean weight the student gives it.
- **a(leak):** the mean weight after the best uniform-leak solve,
  before any prior.
- The same two after the readout with γ = 0.25.

Then three numbers for γ, for each of the two sets of scores:

1. **The naive gap**, b - a. If multiplying scores by n^γ moved the
   slope by γ one for one, this would be the γ needed.
2. **The matching γ:** the γ at which the reweighted, renormalized
   scores have the same slope as the truth. This is the fair version
   of the gap, because renormalizing per item means the slope does not
   move one for one.
3. **The likelihood γ:** the γ that maximizes the mean log of the
   renormalized score at the true folder. This is what a prior fitted
   as a probability model would choose.

γ is searched from 0 to 1.5 in steps of 0.05. Intervals are 95% from
1,000 resamples of items.

**What counts as a match, fixed in advance.**

- *Correcting a base rate:* the matching γ and the likelihood γ both
  lie within 0.10 of the chosen 0.25, or their intervals contain it.
  Then n^0.25 is what brings the scores in line with how often busy
  folders are right.
- *A tuning knob:* the matching γ is more than 0.10 away from 0.25
  (and its interval excludes it). Then hit@50 picked a value for
  ranking reasons that the base rate does not account for.
- If the two γ disagree with each other, that is reported as such.

**Expected from what is already known.** On the reserve students the
naive gap was about 0.55 to 0.6 for the student's scores and 0.8 after
a unit network, well above 0.25. So the naive gap will probably not
match. Whether the matching γ does is the open part.

**What this cannot show.** Agreement of slopes is agreement on
average over folders of a given degree. It does not show that degree
is the right variable; the folder's item count, which the earlier
prior used, may be the real one and degree its stand-in.

### Is the degree prior correcting a base rate: results

`degree_base_rate.py`, fresh split, five seeds per student; numbers in
`results_degree_base_rate.json`. Held-out items; the test items agree
to within 0.03 on every figure and are in the file.

| Student | Scores | b: truth | a: scores | Naive gap b - a | Slope after γ = 0.25 | Matching γ | Likelihood γ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KL only | student | +0.85 [+0.82, +0.89] | +0.30 | +0.55 [+0.52, +0.59] | +0.55 | 0.56 [0.52, 0.59] | 0.55 [0.50, 0.60] |
| KL only | uniform leak | same | +0.25 | +0.61 [+0.57, +0.64] | +0.50 | 0.61 [0.57, 0.64] | 0.60 [0.55, 0.65] |
| margin only | student | same | +0.31 | +0.55 [+0.51, +0.58] | +0.55 | 0.56 [0.52, 0.59] | 0.55 [0.50, 0.60] |
| margin only | uniform leak | same | +0.27 | +0.59 [+0.55, +0.62] | +0.51 | 0.60 [0.56, 0.63] | 0.60 [0.55, 0.65] |
| KL + margin | student | same | +0.35 | +0.50 [+0.47, +0.53] | +0.60 | 0.51 [0.48, 0.54] | 0.50 [0.45, 0.55] |
| KL + margin | uniform leak | same | +0.24 | +0.61 [+0.58, +0.65] | +0.49 | 0.62 [0.59, 0.65] | 0.60 [0.60, 0.65] |

- **There is a real base rate to correct, and it is about n^0.55 to
  n^0.6, not n^0.25.** The truth's slope is +0.85; the student's
  scores have +0.30 to +0.35 and the uniform-leak output +0.24 to
  +0.27.
- **The three ways of measuring the needed γ agree with each other.**
  The naive gap, the γ that matches the slopes and the γ that
  maximizes likelihood all come out at 0.50 to 0.62, and each agrees
  with the others to within 0.02. So here the slope does move about
  one for one with γ, and a prior fitted as a probability model would
  choose the same value as slope matching.
- **None of them is 0.25.** Every interval excludes it, by 0.2 or
  more. After the chosen γ = 0.25 the scores' slope is +0.49 to +0.60,
  still well short of the truth's +0.85.

**Called by the rule in the plan: a tuning knob at 0.25.** The value
that hit@50 chose is less than half of what the base rate calls for.

That is narrower than "the prior is arbitrary". The direction is
right and the base rate is real; what selection for ranking does is
apply about half of it. Held-out hit@50 says so directly: for the
uniform leak with a prior it is 87.42 at γ = 0.25 and 86.59 at 0.5
(KL only), 92.91 and 92.30 (margin only), 92.92 and 92.14 (KL +
margin), and it falls fast beyond that. Full correction is best for
the probability of the true folder and worse for getting it into the
top 50.

A reason this can happen, not tested: the base rate is an average
over folders of a given degree, and applying it in full lifts every
busy folder on every item, including the many items it has nothing to
do with. A ranking measure pays for each of those; a likelihood
averages them away.

**What follows for the write-up.**

- The readout term should be called a learned adjustment in the
  direction of a known base rate, at about half its strength, not a
  prior and not a likelihood correction. dot's caution stands.
- A model fitted by cross-entropy, as the combined softmax is, would
  be expected to want the larger value. The folder prior fitted there
  was on item counts, not degree, so its weight (0.24 to 0.68) is not
  comparable; this was not checked for degree.
- As planned, this does not show that degree is the right variable.
  The folder's item count may be, with degree standing in for it.

## A leak from item counts: plan, written before the run

This section was committed before the run. The results go below it.

**The idea (John's).** Put the items in the graph. An item is a node
with one edge, to its folder, and it absorbs current. A folder with k
items then has k extra paths to ground, so its leak is proportional to
its item count. The leak's shape is no longer a fitted `n^γ`; it comes
from the structure, and only the overall scale is free.

**The leak.**

    leak(f) = λ · (1 + k_f) / mean(1 + k)

`k_f` is the number of student-training items filed at f, so no
held-out or test label is used. The 1 stands for the item being
filed, and keeps folders with no training items reachable (a folder
with zero leak would always score zero). λ is searched over 0.3, 1, 3,
10, 30 on held-out hit@50.

**Arms**, on the saved predictions of the three fresh-split students
(five seeds):

| Arm | What it is |
| --- | --- |
| none | the student's scores |
| uniform leak | best uniform-leak network (settings from the degree-leak run) |
| uniform leak, then degree prior | its scores · n^0.25 (from the previous run) |
| degree leak | leak ∝ n^γ, chosen settings from the degree-leak run |
| item-count leak, unit edges | the structural case: no edge penalty, only λ searched |
| item-count leak, edge exponent free | α over 0, 0.6, 1.3, 2 as well as λ |
| uniform leak, then item-count prior (γ = 1) | scores · (1 + k), the landing-only counterpart with no exponent |
| uniform leak, then item-count prior (γ free) | scores · (1 + k)^γ, γ over 0.1, 0.25, 0.5, 0.75, 1 |

The last two keep the uniform network's routes and change only where
weight lands, so comparing them with the item-count leak separates
route from landing, as in the previous run.

**Measures.** Held-out hit@50 (selection only); on test, hit@10, 50
and 120 and the list size for 90% reliable recall. Paired differences
are against "uniform leak, then degree prior", the form preferred for
the margin students after the last run.

**How it is called, fixed in advance**, on hit@10 and the reliable
list:

- *The structural leak is enough:* the item-count leak with unit
  edges has a reliable list no longer than the degree-prior arm's and
  is not behind it at hit@10 (interval not wholly below zero). Then
  the fitted exponent can be dropped.
- *Routes matter:* the item-count leak beats both item-count prior
  arms on the reliable list by more than 10%, or at hit@10 with an
  interval clear of zero.
- *Landing only:* an item-count prior arm matches the item-count leak
  on both.

**Known in advance.** The base-rate check found that ranking wants
about half of the full correction. A leak proportional to the item
count is a full-strength pull, so it may overshoot in the same way the
degree prior did at γ = 0.5 and above. If the γ-free prior arm chooses
well below 1, that is what happened.

### A leak from item counts: results

`item_count_leak.py`, fresh split, five seeds per student; numbers in
`results_item_count_leak.json`. The first attempt ran out of memory
(it held every arm's scores at once); the script now scores one arm
at a time and the run below is complete.

Differences are against "uniform leak, then degree prior", paired,
with 95% intervals.

| Student | Arm | Setting | Held-out hit@50 | Test hit@10 / 50 / 120 | Reliable 90% list | Minus degree-prior arm: @10 | @50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KL only | uniform leak | | 86.48 | 70.1 / 86.9 / 92.6 | 92 | -1.4 [-2.2, -0.7] | -1.1 [-1.5, -0.6] |
| KL only | uniform leak, then degree prior | n^0.25 | 87.42 | 71.6 / 87.9 / 93.2 | 83 | | |
| KL only | degree leak | | 88.36 | 72.3 / 88.7 / 93.8 | 73 | +0.7 [-0.0, +1.5] | +0.8 [+0.2, +1.3] |
| KL only | **item-count leak, unit edges** | scale 10 | 87.48 | 72.5 / 87.8 / 93.3 | 81 | +0.9 [+0.3, +1.6] | -0.1 [-0.6, +0.4] |
| KL only | uniform leak, then item-count prior, exponent 1 | | 80.57 | 58.6 / 80.5 / 88.4 | 177 | -13.0 [-14.5, -11.6] | -7.5 [-8.7, -6.3] |
| KL only | uniform leak, then item-count prior, exponent free | 0.25 | 87.21 | 71.8 / 87.7 / 93.0 | 86 | +0.2 [-0.4, +0.7] | -0.2 [-0.6, +0.2] |
| margin only | uniform leak | | 92.45 | 82.6 / 92.9 / 95.5 | 34 | -1.1 [-1.6, -0.6] | -0.2 [-0.5, +0.1] |
| margin only | uniform leak, then degree prior | n^0.25 | 92.91 | 83.8 / 93.1 / 96.0 | 31 | | |
| margin only | degree leak | | 93.35 | 83.3 / 93.3 / 96.4 | 31 | -0.5 [-1.1, +0.1] | +0.2 [-0.2, +0.6] |
| margin only | **item-count leak, unit edges** | scale 10 | 92.28 | 83.3 / 92.4 / 95.3 | 36 | -0.4 [-0.9, +0.1] | -0.6 [-1.0, -0.3] |
| margin only | item-count leak, edge exponent free | α 0.6, scale 10 | 92.40 | 83.8 / 92.6 / 95.4 | 34 | +0.0 [-0.4, +0.5] | -0.5 [-0.8, -0.2] |
| margin only | uniform leak, then item-count prior, exponent 1 | | 86.92 | 69.3 / 86.6 / 91.8 | 107 | -14.5 [-15.9, -13.1] | -6.5 [-7.6, -5.6] |
| margin only | uniform leak, then item-count prior, exponent free | 0.1 | 92.57 | 83.2 / 92.8 / 95.6 | 33 | -0.5 [-1.0, -0.1] | -0.3 [-0.5, +0.0] |
| KL + margin | uniform leak | | 92.24 | 81.2 / 92.4 / 95.7 | 39 | -1.7 [-2.3, -1.1] | -0.6 [-1.0, -0.2] |
| KL + margin | uniform leak, then degree prior | n^0.25 | 92.92 | 82.9 / 93.0 / 96.0 | 34 | | |
| KL + margin | degree leak | | 93.14 | 82.2 / 93.2 / 96.1 | 34 | -0.7 [-1.1, -0.2] | +0.2 [-0.1, +0.5] |
| KL + margin | **item-count leak, unit edges** | scale 10 | 92.28 | 82.7 / 92.4 / 95.5 | 39 | -0.2 [-0.7, +0.2] | -0.6 [-0.9, -0.2] |
| KL + margin | item-count leak, edge exponent free | α 0.6, scale 10 | 92.47 | 82.8 / 92.5 / 95.4 | 39 | -0.1 [-0.6, +0.3] | -0.5 [-0.8, -0.2] |
| KL + margin | uniform leak, then item-count prior, exponent 1 | | 86.57 | 69.7 / 86.9 / 91.8 | 107 | -13.2 [-14.6, -11.9] | -6.1 [-7.1, -5.2] |
| KL + margin | uniform leak, then item-count prior, exponent free | 0.1 | 92.51 | 82.1 / 92.6 / 95.8 | 37 | -0.8 [-1.3, -0.3] | -0.4 [-0.8, -0.1] |

(For KL only the free edge exponent chose 0, so that row is the
unit-edges row.)

**Called by the rule in the plan.**

- **The structural leak is enough for the KL-only student, not for
  the margin students.** KL only: reliable list 81 against 83 and
  +0.9 [+0.3, +1.6] at hit@10. Margin students: level at hit@10
  (-0.4 and -0.2, intervals span zero) but the reliable list is 36
  against 31 and 39 against 34, and hit@50 is 0.6 behind with the
  interval clear of zero. On those two it is no better than the plain
  uniform leak on the list (34 and 39).
- **Routes against landing: neither rule is met cleanly.** The
  item-count leak does not beat the exponent-free prior arm by 10% on
  the list (81 / 86, 36 / 33, 39 / 37). The two are close, with the
  leak better at hit@10 and the prior a little better at 50 and 120.

**The count works in the leak at full strength and fails in the
readout at full strength.** Multiplying the scores by the item count
loses 13 to 14.5 points of hit@10. With the exponent free the readout
chooses 0.25, 0.1 and 0.1: the overshoot predicted in the plan. Yet
the same count as a leak, with no exponent, is fine. The difference
is the scale: at the chosen leak scale of 10 most of the current
leaves at the folder it entered, so the count only tilts the result.
The leak's scale is doing the job the exponent does in the readout.
So "no fitted exponent" is true of the shape but not of the strength;
one number is still chosen on held-out data either way.

**What this adds.**

- John's picture holds as a model: items as leaves give a leak
  proportional to the item count, and that network, with unit edges
  and one scale, beats the uniform leak at hit@10 on every student
  (+2.4, +0.7, +1.5 points) and gives the best hit@10 of any single
  solve on KL only (72.5).
- It is not the best form on the margin students. There the degree
  prior on the scores keeps a shorter list and 0.5 to 0.7 more at
  hit@50 and 120.
- Item count and degree are not interchangeable here: the count is
  the better variable at the head of the list and degree at longer
  lists. That bears on the question left open by the base-rate check
  (which variable is the real one): neither alone.

**Default for the margin students: unchanged.** Uniform leak followed
by the degree prior.

## Item shunts and a separate loss: plan, written before the run

This section was committed before the run. The results go below it.

**The idea (John's).** A folder can have a path to ground that is not
one of its items and does not count toward its score. Then each folder
has two:

    item shunts:  conductance λ_item · (1 + k_f) / mean(1 + k)
    loss:         conductance λ_loss, the same at every folder

Current through the item shunts is the folder's score, so
`score(f) ∝ (1 + k_f) · v_f`. Current through the loss is drained and
not scored. The loss sets how far current travels; the item shunts set
where it lands. In the item-count run one scale had to do both.

**Setup.** Solve `(L + diag(λ_item·(1+k)/mean + λ_loss)) v = q` on the
tree with unit edges, and score `(1 + k_f)·v_f`. `k_f` counts the
student's training items, as before. The scores no longer sum to 1
(the loss takes the rest), which does not matter for ranking.

- λ_item over 0.3, 1, 3, 10, 30; λ_loss over 0, 0.1, 0.3, 1, 3, 10, 30.
  λ_loss = 0 is the single-scale item-count leak of the last run.
- Chosen jointly on held-out hit@50; ties go to λ_loss = 0, then the
  smaller values.
- A second search adds the edge exponent α over 0 and 0.6.

**Compared**, per student, on test: hit@10, 50 and 120, the reliable
90% list, and paired differences against the single-scale item-count
leak and against the default (uniform leak, then n^0.25).

**Reported.** The chosen pair; whether the split beats the single
scale (reliable list shorter by more than 10%, or hit@10 ahead with an
interval clear of zero); and the ratio λ_item / λ_loss.

**Stated in advance.** The request expects the item part to come out
weak relative to the loss. The algebra points the other way, and the
last run already measured the limit:

- when the loss dominates, `v` is the uniform-leak solution and the
  score is `(1 + k)·v`: the uniform leak followed by the item-count
  prior at full strength, which lost 13 to 14.5 points of hit@10;
- when the item shunts dominate, `v_f ≈ q_f / (λ_item (1 + k_f))` and
  the count cancels out of the score, leaving the student's scores.

So the readout carries the full count whatever the two scales are, and
the only way to soften it is to make the item shunts strong, not weak.
The prediction is therefore that selection picks λ_loss at or near 0
and little or nothing is gained over the single scale. If that
happens, the split as specified does not separate range from landing,
because the landing weight is fixed at full strength by the readout;
separating them would need the readout's strength to be a third
number.

**Added before any result was seen: the lost fraction (dot's
suggestion).** Current is conserved: of each item's injected unit,
`λ_loss · Σ_f v_f` leaves through the loss and the rest through item
shunts. For the chosen split setting, and for the best setting with a
non-zero loss if the chosen one has none, the test items' lost
fraction is reported as a mean, and separately for items whose true
folder is in the top 50 and items where it is not. It is a diagnostic
of how much of the signal never reaches an item, not a calibrated
probability that none of the folders is right. The whole score vector
of an item is injected in one solve and the result is ranked as it
stands, with no normalizing per source folder.

### Item shunts and a separate loss: results

`split_leak.py`, fresh split, five seeds per student; numbers in
`results_split_leak.json`.

**The prediction in the plan held: the loss is chosen at 0 for every
student.** Held-out hit@50, %, unit edges, at the best item scale (10)
and one smaller:

| Student | Item scale | Loss 0 | 0.1 | 0.3 | 1 | 3 | 10 | 30 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KL only | 10 | **87.48** | 87.43 | 87.37 | 87.09 | 86.58 | 85.22 | 83.38 |
| KL only | 3 | 87.13 | 87.12 | 86.95 | 86.48 | 85.26 | 83.41 | 81.88 |
| margin only | 10 | **92.28** | 92.27 | 92.25 | 91.95 | 91.53 | 90.63 | 89.33 |
| margin only | 3 | 91.99 | 91.97 | 91.86 | 91.50 | 90.79 | 89.47 | 88.03 |
| KL + margin | 10 | **92.28** | 92.24 | 92.17 | 91.93 | 91.38 | 90.29 | 88.67 |
| KL + margin | 3 | 91.66 | 91.59 | 91.47 | 90.90 | 90.13 | 88.67 | 87.17 |

- At every item scale from 1 up, adding loss lowers held-out hit@50,
  steadily. Only at the weakest item scale (0.3) does a little loss
  help, and that whole row is 4 to 5 points below the best.
- So the chosen split *is* the single-scale item-count leak (item 10,
  loss 0), with identical test numbers: 72.5 / 87.8 / 93.3 with a
  reliable list of 81 (KL only), 83.3 / 92.4 / 95.3 and 36 (margin
  only), 82.7 / 92.4 / 95.5 and 39 (KL + margin). The split does not
  beat the single scale.
- With the edge exponent also free, 0.6 is chosen for the two margin
  students, still with loss 0: +0.5 [+0.2, +0.7] at hit@10 on margin
  only, nothing elsewhere. That is the same setting the item-count
  run found.
- Against the default (uniform leak, then n^0.25) nothing changes
  from the last run: ahead at hit@10 on KL only, 0.5 to 0.7 behind at
  hit@50 and 120 on the margin students.
- **The item part is not weak relative to the loss; it is the whole
  of it.** The reason is the one given in the plan: the readout
  `(1 + k)·v` carries the count at full strength, and loss moves the
  model toward the arm that lost 13 points. As dot notes, the item
  shunts also set how far current travels, so the extra knob varies
  the unscored loss without making the two effects separate.

**The lost fraction** (diagnostic only). The chosen setting loses
nothing. On test items, for the best setting that has a loss and two
larger ones for scale:

| Student | Item, loss | Held-out hit@50 | Lost, mean | True folder in top 50 | Not in top 50 | 10th to 90th percentile |
| --- | --- | --- | --- | --- | --- | --- |
| KL only | 10, 0.1 | 87.43 | 1.37% | 1.37% | 1.39% | 1.27 to 1.46% |
| KL only | 10, 3 | 86.58 | 27.9% | 27.8% | 28.1% | 26.3 to 29.2% |
| KL only | 3, 3 | 85.26 | 53.1% | 53.0% | 53.3% | 50.9 to 55.1% |
| margin only | 10, 0.1 | 92.27 | 1.41% | 1.41% | 1.41% | 1.33 to 1.47% |
| margin only | 10, 3 | 91.53 | 28.3% | 28.3% | 28.5% | 27.0 to 29.5% |
| margin only | 3, 3 | 90.79 | 53.7% | 53.6% | 53.8% | 52.0 to 55.2% |
| KL + margin | 10, 0.1 | 92.24 | 1.38% | 1.38% | 1.39% | 1.28 to 1.47% |
| KL + margin | 10, 3 | 91.38 | 27.9% | 27.9% | 28.1% | 26.4 to 29.4% |
| KL + margin | 3, 3 | 90.13 | 53.1% | 53.1% | 53.3% | 51.0 to 55.2% |

- The lost fraction is almost the same for every item: the 10th and
  90th percentiles are within a tenth of each other in relative
  terms. It is set by the two scales, not by the item.
- It does not tell found items from missed ones. Items whose true
  folder is outside the top 50 lose 0.0 to 0.3 points more than the
  rest, on a base of 1 to 53 points.
- So on this data it is not a usable "none of these folders" signal,
  calibrated or otherwise. A loss that is the same at every folder
  takes nearly the same share from every item. It could only carry
  information if the loss differed between folders.

**Where this leaves the structural picture.** Items as leaves gives a
sound single-scale network. Giving each folder a second, unscored path
to ground adds nothing here: it is not chosen, and its lost fraction
is not informative. Separating range from landing needs the strength
of the readout as its own number, which is what the default already
has (a leak for the range and n^0.25 for the landing).

## Voltage against collected current, network frozen: plan, written before the run

This section was committed before the run. The results go below it.

**Why (dot's point).** For a fixed network and input there is one
solution. The voltages are the ones that minimize the resistor energy
minus the work supplied by the injected currents. Two readouts can be
taken from it: the voltage `V_f`, or the current collected at the
folder, `g_f · V_f`. With unequal shunts these can order folders
differently, so they are two rankings, not two descriptions of one.
Every network so far was scored by collected current only. What the
circuit solves and what the ranking experiment rewards should be
looked at apart.

**Step 1: freeze the network, score both readouts.** For each student
(fresh split, five seeds), with the settings already chosen:

| Network | Shunts |
| --- | --- |
| uniform leak | equal, so the two readouts must give the same ranking: a check |
| degree leak | ∝ n^γ |
| item-count leak, single scale | ∝ 1 + k |

The chosen split leak has no loss and is the item-count leak, so it
is not a separate row. To show a network with an unscored loss, one
fixed split (item scale 10, loss 3) is added, labelled as not chosen;
its current readout uses the item shunt only.

Reported: test hit@10, 50 and 120 and the reliable 90% list for each
readout, paired voltage-minus-current differences, and how often the
two readouts disagree on the top 10 (the share of items whose top-10
sets differ, and the mean number of folders they share).

**Step 2: tune the network for each readout separately.** Same
selection as before (held-out hit@50), once per readout:

- degree-leak family: α in 0, 0.6, 2; γ in -1, -0.5, 0, 0.5, 1; mean
  leak in 0.3, 1, 3, 10, 30;
- item-count family: α in 0, 0.6, 1.3, 2 and the same five scales.

γ now runs negative as well, because for a voltage readout the pull
toward busy folders would have to come from a *smaller* leak there.
Reported: the chosen settings per readout and the same test measures,
set beside step 1 to show how much retuning makes up for the readout.

**Stated in advance.**

- Uniform leak: identical rankings, top-10 sets never differ. If they
  do, something is wrong.
- Voltage divides the collected current by the shunt, so on the
  frozen degree and item-count networks it removes the pull toward
  busy folders that those shunts gave. It should lose most of their
  gain over the uniform leak.
- After retuning, the voltage readout can get the pull back only by
  inverting the shunts (γ < 0), which also changes the routes the
  other way. Whether that works is the open question.

### Voltage against collected current: results

`frozen_readouts.py`, fresh split, five seeds per student; numbers in
`results_frozen_readouts.json`.

**Step 1, network frozen.** Test hit@10 / 50 / 120 and the reliable
90% list, both readouts from the same solves.

| Student | Network | Voltage | List | Collected current | List | Voltage minus current at hit@10 | Top-10 sets differ | Shared of 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KL only | uniform leak | 70.1 / 86.9 / 92.6 | 92 | 70.1 / 86.9 / 92.6 | 92 | 0 | 0.0% | 10.00 |
| KL only | degree leak | 60.2 / 80.1 / 88.7 | 163 | 72.3 / 88.7 / 93.8 | 73 | -12.1 [-13.6, -10.5] | 98.5% | 5.53 |
| KL only | item-count leak | 48.6 / 68.7 / 77.6 | over 512 | 72.5 / 87.8 / 93.3 | 81 | -23.9 [-25.9, -21.9] | 99.8% | 4.26 |
| KL only | split, item 10, loss 3 (not chosen) | 52.6 / 72.1 / 80.2 | 466 | 71.1 / 86.8 / 92.5 | 97 | -18.5 [-20.4, -16.4] | 99.8% | 4.25 |
| margin only | uniform leak | 82.6 / 92.9 / 95.5 | 34 | 82.6 / 92.9 / 95.5 | 34 | 0 | 0.0% | 10.00 |
| margin only | degree leak | 71.2 / 86.8 / 91.9 | 109 | 83.3 / 93.3 / 96.4 | 31 | -12.0 [-13.5, -10.6] | 97.4% | 6.59 |
| margin only | item-count leak | 60.7 / 77.0 / 83.4 | 440 | 83.3 / 92.4 / 95.3 | 36 | -22.6 [-24.4, -20.8] | 99.9% | 4.93 |
| margin only | split, item 10, loss 3 (not chosen) | 65.5 / 80.8 / 86.7 | 293 | 82.7 / 91.9 / 94.9 | 41 | -17.3 [-19.1, -15.4] | 99.9% | 4.89 |
| KL + margin | uniform leak | 81.2 / 92.4 / 95.7 | 39 | 81.2 / 92.4 / 95.7 | 39 | 0 | 0.0% | 10.00 |
| KL + margin | degree leak | 69.8 / 86.7 / 92.7 | 92 | 82.2 / 93.2 / 96.1 | 34 | -12.4 [-13.9, -11.0] | 97.5% | 6.48 |
| KL + margin | item-count leak | 59.4 / 75.9 / 83.5 | 348 | 82.7 / 92.4 / 95.5 | 39 | -23.3 [-25.2, -21.2] | 99.9% | 4.71 |
| KL + margin | split, item 10, loss 3 (not chosen) | 63.9 / 79.4 / 86.7 | 254 | 81.5 / 91.5 / 95.0 | 46 | -17.6 [-19.5, -15.7] | 99.8% | 4.64 |

- **The check passes.** With equal shunts the two readouts give the
  same ranking on every item.
- **With unequal shunts they are different rankings, as dot said.**
  The top-10 sets differ on 97 to 100% of items and share only 4 to 7
  folders of 10.
- **On a network tuned for current, voltage is far worse**: 12 points
  of hit@10 on the degree leak and 23 to 24 on the item-count leak. It
  is worse than no re-ranker at all (70.3, 83.1, 82.3). The prediction
  was that voltage would lose the networks' gain; it loses much more
  than that, because dividing by the shunt does not just remove the
  pull toward busy folders, it reverses it.

**Step 2, tuned for each readout.**

| Student | Family | Readout | Chosen setting | Held-out hit@50 | Test hit@10 / 50 / 120 | List |
| --- | --- | --- | --- | --- | --- | --- |
| KL only | degree leak | voltage | α 2, γ -1, leak 1 | 87.62 | 71.3 / 88.0 / 93.2 | 80 |
| KL only | degree leak | current | α 0, γ 0.5, leak 1 | 88.36 | 72.3 / 88.7 / 93.8 | 73 |
| KL only | item count | voltage | α 0, scale 0.3 | 75.70 | 54.3 / 75.3 / 84.8 | 243 |
| KL only | item count | current | α 0, scale 10 | 87.48 | 72.5 / 87.8 / 93.3 | 81 |
| margin only | degree leak | voltage | α 2, γ -1, leak 1 | 93.24 | 82.5 / 93.2 / 96.0 | 31 |
| margin only | degree leak | current | α 0, γ 0.5, leak 1 | 93.35 | 83.3 / 93.3 / 96.4 | 31 |
| margin only | item count | voltage | α 0, scale 0.3 | 82.49 | 65.4 / 82.8 / 88.9 | 177 |
| margin only | item count | current | α 0.6, scale 10 | 92.40 | 83.8 / 92.6 / 95.4 | 34 |
| KL + margin | degree leak | voltage | α 2, γ -1, leak 1 | 92.95 | 81.8 / 92.9 / 95.9 | 35 |
| KL + margin | degree leak | current | α 0.6, γ 0.5, leak 1 | 93.14 | 82.2 / 93.2 / 96.1 | 34 |
| KL + margin | item count | voltage | α 0, scale 0.3 | 81.97 | 64.5 / 82.8 / 89.4 | 161 |
| KL + margin | item count | current | α 0.6, scale 10 | 92.47 | 82.8 / 92.5 / 95.4 | 39 |

- **In the degree family, retuning makes up almost all of it.** For a
  voltage readout the search inverts the shunts (γ = -1: busy folders
  leak *less*, so they hold a higher voltage) and brings back a steep
  edge penalty (α = 2). That network is within 0.4 to 1.0 points of
  the current-tuned one at hit@10 and 0.1 to 0.7 at hit@50, with
  reliable lists of 80, 31 and 35 against 73, 31 and 34. Both chosen
  values are at the edge of their grids (γ = -1, α = 2), so the
  voltage arm may have a little more to give.
- **In the item-count family it cannot.** The shunts are fixed to the
  count and only the scale is free, so nothing can invert them.
  Voltage picks the weakest scale and still ends 18 to 19 points of
  hit@10 behind.
- **Collected current is ahead or level on every row.**

**What this separates.**

1. *What the circuit solves* is one voltage field per network.
2. *What the experiment rewards* depends on the readout, and the
   tuned network is shaped by it. The same ranking quality is reached
   by two opposite networks: shunts growing with degree and no edge
   penalty, read by current; or shunts shrinking with degree and an
   edge penalty of 2, read by voltage. So a fitted leak exponent, or a
   fitted edge exponent, says nothing about the folder tree by itself.
   It is half of a pair with the readout.
3. This also puts the learned edge exponent of about 2 in its place
   once more. It reappears here exactly when the readout cannot favour
   busy folders directly, which is the reading the fixed-exponent and
   prior tests gave.

The structural model, items as leaves, picks out collected current as
the readout that matches it: the current into a folder's items is the
thing being predicted. On that model voltage is not an alternative
reading of the same answer, and the numbers agree.

## Flattened input and a nonlinear leak: plan, written before the run

This section was committed before the run. The results go below it.

**The idea (John's).** More leakage at higher voltage fits the fat
tail. A plain resistor already leaks in proportion to voltage, so this
means a leak that grows faster than that. It takes a larger share from
the folders the student is surest of, so the weaker scores further out
count for more. The misses at long lists are folders the student
ranked low, not ones it ranked confidently wrong.

**Baseline.** The default: the best uniform-leak network of each
student (settings from the degree-leak run), read as collected current
times n^0.25. Three fresh-split students, five seeds.

**Test 1, a proxy: flatten the input.** Replace the student's scores q
by q^p_in, renormalized, for p_in in 1, 0.75, 0.5, 0.35, 0.25, then
the usual uniform-leak solve and the same readout. Because flattening
changes how much there is to spread, the leak is searched with it
(0.3, 1, 3, 10, 30); the edge exponent stays at the default's. Chosen
on held-out hit@50.

**Test 2, the nonlinear leak.** Each folder's leak current is

    I_f = λ · V_f · (V_f / V0)^(p-1)

so above the reference voltage V0 a folder leaks more than a resistor
would, and below it less. With one unit injected and a linear leak the
voltages are of order 1/λ, so V0 is set as c/λ, with c the score level
at which the two leaks are equal.

- p in 1.25, 1.5, 2; c in 0.01, 0.1, 1; λ in 1, 3, 10; the default's
  edge exponent. Chosen on held-out hit@50.
- Solved by Newton's method on `L V + I(V) = q`. Each Newton step is a
  linear system on the tree with a different diagonal for every item,
  solved exactly by one pass up and one pass down the tree for all
  items at once. Up to 40 steps, stopped when the largest residual is
  below 1e-9 of the injected current.
- **Checks reported:** at p = 1 the solver must reproduce the sparse
  linear solve; and for every setting, the number of steps taken and
  the largest residual left, with any setting that did not converge
  named and excluded from selection.
- Two readouts, each times n^0.25: voltage, and collected current
  `I_f`. With a nonlinear leak these rank differently (current is
  V^p), so both are scored and the better on held-out is reported,
  with the other beside it.

**Measures.** Test hit@10, 50 and 120, the reliable 90% list, and
paired differences against the default.

**What would support the idea, fixed in advance.** A gain that shows
at hit@120 and on the reliable list, with hit@10 flat or slightly
down: that is the signature of a fatter tail. A gain at hit@10 only
would be something else. No gain on the list from either test means
clipping the peaks does not reach the items in the tail.

**Stated in advance.** Three earlier attempts on the tail (a uniform
floor, a background node, a second long-range leak) moved the misses
at 120 by 0.1 to 0.3 points. The linear re-rankers cannot reorder two
folders that the same item scores, beyond what the tree does; a
nonlinear one can. So this is a different kind of change, but the
prior from those results is that the tail is hard to move.

### Flattened input and a nonlinear leak: results

`nonlinear_leak.py`, fresh split, five seeds per student (one student
per run with `--only-label`); numbers in `results_nonlinear_leak.json`.

**Solver checks.** At power 1 the tree solver matches the sparse
linear solve to a relative error below 4e-16. Newton took 4 to 14
steps over all 27 settings and every student, the largest residual
left was below 1e-9 of the injected current, and no setting failed to
converge.

Differences are against the default, paired, with 95% intervals.

| Student | Arm | Chosen setting | Held-out hit@50 | Test hit@10 / 50 / 120 | Reliable 90% list | Minus default: @10 | @50 | @120 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KL only | default | leak 3 | 87.42 | 71.6 / 87.9 / 93.2 | 83 | | | |
| KL only | flattened input | p_in 0.75, leak 1 | 87.59 | 71.0 / 88.0 / 93.3 | 80 | -0.6 [-1.0, -0.1] | +0.1 [-0.3, +0.4] | +0.0 [-0.2, +0.3] |
| KL only | nonlinear leak, voltage | p 1.25, level 0.1, leak 1 | 87.72 | 71.3 / 88.0 / 93.4 | 80 | -0.3 [-0.8, +0.3] | +0.1 [-0.3, +0.5] | +0.2 [-0.2, +0.6] |
| KL only | nonlinear leak, current | p 1.25, level 1, leak 3 | 87.61 | 71.5 / 88.1 / 93.3 | 80 | -0.1 [-0.5, +0.3] | +0.1 [-0.2, +0.4] | +0.1 [-0.2, +0.3] |
| margin only | default | leak 3 | 92.91 | 83.8 / 93.1 / 96.0 | 31 | | | |
| margin only | flattened input | p_in 1, leak 1 | 93.18 | 83.3 / 93.1 / 95.9 | 30 | -0.5 [-0.9, -0.1] | +0.1 [-0.2, +0.3] | -0.1 [-0.3, +0.1] |
| margin only | nonlinear leak, voltage | p 1.25, level 1, leak 3 | 93.20 | 83.3 / 93.2 / 96.0 | 30 | -0.5 [-0.8, -0.2] | +0.1 [-0.1, +0.3] | -0.0 [-0.2, +0.2] |
| margin only | nonlinear leak, current | p 1.25, level 0.1, leak 3 | 93.23 | 83.7 / 93.1 / 95.9 | 30 | -0.1 [-0.3, +0.1] | +0.0 [-0.1, +0.2] | -0.1 [-0.2, +0.1] |
| KL + margin | default | leak 3 | 92.92 | 82.9 / 93.0 / 96.0 | 34 | | | |
| KL + margin | flattened input | p_in 1, leak 1 | 93.07 | 82.3 / 93.1 / 96.0 | 34 | -0.6 [-1.0, -0.2] | +0.1 [-0.2, +0.4] | -0.1 [-0.2, +0.1] |
| KL + margin | nonlinear leak, voltage | p 1.25, level 1, leak 3 | 93.13 | 82.5 / 93.1 / 96.0 | 34 | -0.4 [-0.7, -0.1] | +0.1 [-0.1, +0.4] | +0.0 [-0.1, +0.2] |
| KL + margin | nonlinear leak, current | p 1.5, level 0.1, leak 3 | 93.16 | 82.6 / 93.0 / 95.9 | 35 | -0.3 [-0.6, +0.1] | +0.0 [-0.2, +0.2] | -0.1 [-0.3, +0.1] |

**Flattened input.** Held-out hit@50, %, by input power (best leak):

| Student | 1 | 0.75 | 0.5 | 0.35 | 0.25 |
| --- | --- | --- | --- | --- | --- |
| KL only | 87.57 | 87.59 | 87.19 | 85.41 | 81.57 |
| margin only | 93.18 | 93.08 | 92.60 | 91.17 | 86.75 |
| KL + margin | 93.07 | 93.00 | 92.48 | 91.06 | 88.35 |

- Flattening is not wanted. No flattening is chosen for the two
  margin students and 0.75 for KL only, by 0.02 points. Anything
  stronger loses, 4.7 to 6.4 points at 0.25.
- What selection did change is the leak, 3 to 1, a retuning that the
  default's readout allows. On test that is level at 50 and 120 and
  0.5 to 0.6 points *down* at hit@10.

**Nonlinear leak.** Best held-out hit@50, %, by power (voltage /
current readout):

| Student | Linear (default) | p = 1.25 | 1.5 | 2 |
| --- | --- | --- | --- | --- |
| KL only | 87.42 | 87.72 / 87.61 | 87.72 / 87.58 | 87.43 / 87.51 |
| margin only | 92.91 | 93.20 / 93.23 | 93.11 / 93.19 | 92.91 / 93.12 |
| KL + margin | 92.92 | 93.13 / 93.11 | 93.12 / 93.16 | 92.80 / 93.04 |

- The mildest nonlinearity is chosen in five cases of six, and
  held-out falls back toward the linear value as the power rises.
- On test nothing moves at 50 or 120: every difference is between
  -0.1 and +0.2 with an interval spanning zero.
- The reliable list goes 83 → 80, 31 → 30 and 34 → 34 or 35. That is
  1 to 3 folders, under 4%.
- Hit@10 is level or slightly down (0.1 to 0.5).

**Called by what the plan fixed.** The signature of a fatter tail
would be a gain at hit@120 and on the reliable list with hit@10 flat.
Neither test shows it. The idea is not supported on this data.

**Why it probably does not reach the tail.** A leak that grows with
voltage takes most from the folders with the highest voltage, which
are the folders the student scored highest. For an item in the tail
the true folder is one the student scored low, so its voltage is low
and a nonlinear leak takes *less* from it than a resistor would in
absolute terms, but it also receives little, and what the peaks give
up is spread over their own neighbourhoods, not sent to where the true
folder is. Clipping peaks changes how much is spread, not where it
goes. The same holds for flattening the input. This is consistent
with every earlier attempt on the tail: the items found late are far,
on the tree, from anything the student scored well, so no
redistribution along the tree from the student's own scores finds
them.

**Where the tail stands.** Five changes have now been tried on it: a
uniform floor, a background node, a second long-range leak, a
flattened input and a nonlinear leak. None moved the misses at 120 by
more than 0.3 points. The reductions that did happen came from the
student's loss (the reliable list from 114 to 44 or 48) and from
getting the landing right (to 31 or 34). The remaining tail looks
like a property of what the student cannot see in the text, not of
the re-ranker.

## The re-ranker as Prolog: plan, written before the code

This section was committed before any of the code it describes.

**Goal.** Write the re-ranker the tests settled on as Prolog
declarations, evaluate them exactly in SWI-Prolog, generate the
backend code from the same clauses, and check both against the Python
used in the tests.

**What exists to build on.** The declarative-model targets on `main`
(`src/unifyweaver/targets/declarative_model_spec.pl`,
`declarative_model_torch.pl`) and, on draft #4487, a JAX generator
(`declarative_model_jax.pl`). Their convention is used here: a spec is
a file of clauses read as data; an SWI reference evaluates it; a
generator emits a Python module from the same clause list, with a hash
of the spec; anything unsupported raises an error and is never
repaired. Those targets cover a student that is a weighted sum of
frozen experts with a KL objective. They have no graph, no linear
solve and no resistance predicate: the request mentions a Prolog
resistance predicate bound to the JAX solver in #4487, and I could not
find one there (its README says the teacher is the exact tree distance,
"no Laplacian features"). So the re-ranker is a new slice beside them,
not an extension of an existing binding. It lives in
`prototypes/embedding_student_sweep/prolog/` and touches nothing under
`src/`.

**The spec** (`reranker_spec.pl`), in terms of data predicates
`parent/2` and `item_count/2`:

- `edge_weight(U, V, W)`: the degree form, with exponent `alpha`;
- `leak_weight(Kind, F, G)` for `uniform`, `degree` and `item_count`;
- `readout(Kind, V, G, S)` for `voltage` and `current`;
- `prior(F, P)`: the degree prior n^e;
- `normalize/2` declarations (mean conductance 1, mean leak = the leak
  scale), `setting/2` for the numbers, and one `reranker/3` fact that
  names the solve, the leak kind and the readout.

**The pieces.**

1. `reranker_reference.pl`: reads the spec, evaluates the rules on the
   data, and solves `(L + diag(leak)) v = q` exactly on the tree by one
   pass up and one pass down.
2. `reranker_gen.pl`: lowers the rule bodies (arithmetic over degrees,
   item counts and settings) to Python expressions and emits a module
   for JAX or for PyTorch. Settings stay run-time arguments, so they
   can be differentiated later.
3. `reranker_runtime.py`: the generic part the generated module calls,
   a tree solve for JAX written level by level so it runs on a GPU and
   differentiates. Not generated: like the training loop in #4487, the
   solver is a fixed kernel and only what depends on the spec is
   generated.
4. `check_parity.py`: a random tree and random score vectors from a
   fixed seed (no data files needed), and optionally the real folder
   tree. It compares three answers for every leak kind and readout:
   the sparse solve the tests used, the SWI reference, and the
   generated JAX module.

**Tolerance.** Scores are compared after scaling each item's vector
to sum 1 (voltage readouts do not sum to 1 otherwise): largest
absolute difference at most 1e-9 between the SWI reference and the
sparse solve, and at most 1e-9 for JAX in 64-bit. Rankings must be
identical.

**To be reported.** What is generated today, what is not, and what a
JAX or PyTorch backend still needs.

### The re-ranker as Prolog: results

Files are in `prolog/`. Nothing under `src/` was changed.

| File | What it is |
| --- | --- |
| `reranker_spec.pl` | the re-ranker as declarations: `edge_weight/3`, `leak_weight/3` for three kinds, `readout/4` for two, `prior/2`, `normalize/2`, `setting/2`, `reranker/3` |
| `reranker_reference.pl` | reads the spec, checks it, evaluates it in SWI-Prolog with an exact tree solve |
| `reranker_gen.pl` | generates a JAX or PyTorch module from the same clauses |
| `reranker_runtime.py` | the fixed kernel: tree tables, normalization, the level-by-level solve in JAX |
| `reranker_eval.pl`, `check_parity.py` | run the reference on a data file; compare the three answers |

**Parity.** `check_parity.py` compares, for every leak kind (uniform,
degree, item count), both readouts, with and without the prior, at two
sets of settings (24 cases): the sparse solve the test scripts used,
the SWI reference, and the generated JAX module in 64-bit.

| Tree | Folders | Score vectors | Worst SWI difference | Worst JAX difference | Top-50 order | Result |
| --- | --- | --- | --- | --- | --- | --- |
| random, fixed seed | 300 | 6 | 9.7e-17 | 5.6e-17 | identical in all cases | pass at 1e-9 |
| the real folder tree and item counts | 6,174 | 3 | 6.0e-17 | 9.8e-18 | identical in all cases | pass at 1e-9 |

Differences are the largest absolute difference after scaling each
vector to sum 1. All three agree to rounding. The score vectors are
random and peaked, not a student's; the real-tree run uses the
fixture's tree and training item counts. Numbers are in
`results_prolog_parity.json` and `results_prolog_parity_real_tree.json`.

The generated JAX module also differentiates through the solve: the
derivative of a score with respect to the edge exponent `alpha`
matches a finite difference to nine digits on both trees.

**What is generated from Prolog today.**

- The edge conductance, each leak shape, each readout and the prior,
  as array expressions, for JAX and for PyTorch. The rule bodies may
  use `degree/2`, `item_count/2`, `mean_square_degree/1`, `setting/2`
  and arithmetic with `+ - * / **`, unary minus, `exp`, `log`, `sqrt`.
- The choice of leak kind, readout and prior, the settings, the two
  normalizations, and a hash of the spec.
- Settings are run-time arguments of the generated functions, so the
  same module serves a search over them or a gradient.
- A change to the spec reaches both sides: the variants in the parity
  check are made by changing clauses, not by editing Python.

**What is not generated.**

- **The solve.** `solve(leaky_laplacian)` is a name the generator
  recognizes and the runtime implements. It is a fixed kernel, as the
  training loop is in #4487, not something lowered from clauses.
- **The PyTorch side beyond the expressions.** The PyTorch module is
  emitted and is valid Python, but the tree kernel is written for JAX
  only, and PyTorch is not installed here, so the PyTorch module has
  not been run.
- **Anything about the student.** The spec starts from a score vector
  q. Joining it to a `student_logit/4` spec is not done.
- **Training.** Settings are numbers, not `param/2` + `init/2`, and
  there is no objective. The gradient works; nothing uses it yet.
- **The other forms tested**: the gloss term on edges, per-edge
  corrections, extra hypernym edges (not a tree, so not this kernel),
  the hop kernel, the two-leak mix, the combined softmax, the unscored
  loss and the nonlinear leak. Of these the hop kernel and the softmax
  features matter most, since the combined softmax is the other
  current best.

**What a GPU backend still needs.**

1. *A place in the compiler.* This lives in the prototype folder with
   its own reader and generator. It follows the conventions of
   `declarative_model_spec.pl` and `declarative_model_torch.pl` but
   does not share code with them. Moving it under
   `src/unifyweaver/targets/` and sharing the expression lowering is
   the first step, and should wait for #4487 so there is one JAX
   generator, not two. The request describes a resistance predicate
   already bound to the JAX solver in #4487; I did not find one there,
   so there was no binding to build on.
2. *A solver kernel per backend.* The JAX kernel uses one scatter per
   tree level (15 levels here). It is exact and differentiable, and
   has only been run on CPU; nothing here measures it on a GPU. A
   PyTorch kernel is the same code with `index_add`. For graphs that
   are not trees (the all-hypernyms graph, or the general operator in
   `docs/design/LEAKY_GRAPH_DIFFUSION.md`) a different kernel is
   needed: conjugate gradients, or a sparse factorization.
3. *Batch and memory.* The solve is O(items × folders) in memory: 105
   MB per 2,128 items at 6,174 folders in 64-bit. At a million folders
   it needs the bounded local form
   (`docs/design/LOCAL_GROUNDED_DIFFUSION.md`), not this kernel.
4. *Parameters and an objective.* To fit `alpha`, the leak scale or
   the prior exponent on the device, the settings have to become
   `param/2` declarations with the margin or cross-entropy objective
   of the tests declared beside them.
5. *32-bit behaviour.* Parity was checked in 64-bit. GPUs usually run
   32-bit, and the solve divides by small pivots at leaves; that needs
   its own tolerance check.
6. *The data predicates.* `parent/2` and `item_count/2` are read from
   facts in SWI and passed as arrays in Python. A generated loader
   that turns the facts into the arrays, with the ID order fixed in
   one place, is missing; today the check script writes both.

## The Prolog re-ranker, second slice: plan, written before the code

This section was committed before any of the code it describes.

**Priorities (John's).** The missing pieces and the GPU gaps come
first. Lowering the solve itself into backend-specific predicates is a
much bigger task and waits; the solve stays a fixed kernel.

**1. Parameters and an objective in the spec.**

- `param(Name, Constraint)` and `init(Name, Value)`, as in the
  declarative-model specs, for numbers that may be fitted; `setting/2`
  stays for numbers that are fixed. A rule reads either with the same
  goal. Constraints: `nonneg`, `positive`, `signed`.
- `objective(margin(top(10), margin(1.0)))`, the top-10 margin loss of
  the tests, and `objective(cross_entropy)`, the softmax loss to the
  true folder.
- `optimizer(sgd, [learning_rate(X)])`, as in #4487.
- The generator emits the parameter table and their constraints; the
  runtime has the loss and the update step. The gradient comes from
  differentiating the generated module through the kernel.
- **Checks:** the gradient of the margin loss with respect to the edge
  exponent and the leak scale against `learn_edges.py`'s hand-written
  adjoint gradient on the real tree (the one the tests verified
  against finite differences), and against finite differences; and a
  short fit that lowers the loss.

**2. The other tested forms.**

- *The hop kernel:* `hop(temperature(T))`, the two-pass tree sum, as a
  second fixed kernel. Checked against `tree_two_pass.tree_sum` and in
  the SWI reference.
- *The combined softmax:* `combine(softmax, [Feature-Weight, ...])`
  over the features `student`, `hop`, `laplace` and `prior`, each the
  log of a score, standardized by `standardize(Feature, Mean, Sd)`
  facts, with the weights as parameters. Checked against the formula
  of `softmax_features.py`.

**3. GPU-gap code that can be written and checked on a CPU.**

- *A PyTorch kernel* beside the JAX one, for the tree solve and the
  hop kernel, checked against the same reference. PyTorch is installed
  CPU-only if the package index allows it; if not, that is reported
  and the kernel stays unrun.
- *A solver for graphs that are not trees:* conjugate gradients on the
  edge list, in JAX, differentiable through the solve by the implicit
  rule. Checked against the sparse factorization on a tree with extra
  edges, and in the SWI reference on a small graph by dense
  elimination.
- *Memory at a million folders:* a written plan with the arithmetic,
  not code.

**Tolerances.** 1e-9 for exact kernels in 64-bit, as before. For
conjugate gradients, the residual tolerance is set to 1e-12 and
agreement with the factorization is required to 1e-8. Gradients must
agree with the adjoint or finite differences to six digits.

**To be reported.** Exactly what still needs a GPU, with the commands
to run on the PC: 32-bit behaviour, both kernels on the GPU, and
memory at scale.

### The Prolog re-ranker, second slice: results

Files in `prolog/`; nothing under `src/` was changed. PyTorch 2.15
installed from the package index (a CUDA build; there is no GPU here,
so it ran on the CPU).

**What was added.**

| Piece | In the spec | Kernel or runtime |
| --- | --- | --- |
| Parameters | `param/2` + `init/2` for the edge exponent, the leak scale and the softmax weights; `setting/2` for fixed numbers; a rule reads either with `setting/2` | parameter table and constraints generated; `init_params`, `clamp` |
| Objective | `objective(margin(top(10), margin(1.0)))` or `objective(cross_entropy)`; `optimizer(sgd, [learning_rate(X)])` | `loss`, `fit` (SGD) |
| Hop kernel | `hop(temperature(T))`, `combine(hop)` | `hop_jax`, `hop_torch` |
| Combined softmax | `combine(softmax, [Feature-Weight, ...])` over `student`, `hop`, `laplace`, `prior`, with `standardize(Feature, Mean, Sd)` | in `logits` |
| Graphs that are not trees | `extra_edge/2` data facts | `solve_cg_jax`: preconditioned conjugate gradients on the edge list, differentiated by the implicit rule |
| PyTorch | the same generated expressions | `solve_tree_torch`, `hop_torch`, the loss |

The SWI reference covers all of it: the hop kernel by two passes, the
softmax, both objectives, and graphs with extra edges by dense
elimination (small graphs only, by design).

**Parity** (`check_parity.py`). Largest absolute difference in the
logits, or in the loss, against a NumPy/SciPy reference written the
way the test scripts compute it. 36 cases per tree.

| Group | Cases | Random tree, 300 folders: SWI / JAX / PyTorch | Real tree, 6,174 folders: SWI / JAX / PyTorch | Tolerance |
| --- | --- | --- | --- | --- |
| Leaky solve on a tree (3 leaks × 2 readouts × prior × 2 settings) | 24 | 1.1e-14 / 3.6e-15 / 3.6e-15 | 2.0e-13 / 8.9e-15 / 8.9e-15 | 1e-9 |
| Hop kernel, against `tree_two_pass.tree_sum` | 2 | 5.3e-15 / 1.8e-15 / 0 | 7.1e-15 / 3.6e-15 / 0 | 1e-9 |
| Combined softmax | 3 | 7.1e-15 / 7.1e-15 / 3.6e-15 | 3.6e-14 / 1.1e-14 / 3.6e-15 | 1e-9 |
| Objective (margin and cross-entropy) | 4 | 3.6e-15 / 3.6e-15 / 0 | 4.9e-15 / 1.8e-15 / 4.4e-16 | 1e-9 |
| Leaky solve with extra edges (7 and 153), conjugate gradients | 3 | 1.1e-14 / 4.0e-10 / not written | not run (too big for the dense reference) / 4.3e-9 / not written | 1e-8 |

All pass. Numbers are in `results_prolog_parity.json` and
`results_prolog_parity_real_tree.json`.

**Gradients.** The margin loss, differentiated through the generated
module and the tree kernel, on the real tree:

| With respect to | JAX | PyTorch | `learn_edges.py` adjoint | Finite difference |
| --- | --- | --- | --- | --- |
| edge exponent | +4.312698958e-03 | +4.312698958e-03 | +4.312698958e-03 | +4.312699309e-03 |
| leak scale | +3.445633050e-02 | +3.445633050e-02 | +3.445633050e-02 | +3.445633046e-02 |

The loss value itself agrees with `learn_edges.py` to twelve digits
(2.169899780845). So the generated module reproduces the gradient the
learned-edge-weight tests were run with, without the hand-written
adjoint. Thirty SGD steps through the generated module lower the loss
(2.16990 to 2.16828 on the real tree, 4.843 to 4.728 on the random
one); that is a check that fitting runs, not a fit worth reporting.

**32-bit, on the CPU** (`gpu_check.py` run here without a GPU; random
tree of 6,174 folders, 64 score vectors; in
`results_prolog_32bit_cpu.json`):

| Variant | 64-bit error: JAX / PyTorch | 32-bit error: JAX / PyTorch | Top-1, top-10 and top-50 sets in 32-bit |
| --- | --- | --- | --- |
| default | 1.8e-14 / 3.6e-15 | 4.0e-7 / 3.0e-6 | all identical |
| degree leak | 2.1e-14 / 7.1e-15 | 3.7e-7 / 2.4e-6 | all identical |
| item-count leak | 2.5e-14 / 7.1e-15 | 3.9e-7 / 4.6e-6 | all identical |
| hop kernel | 3.6e-15 / 0 | 2.6e-6 / 2.7e-6 | all identical |
| combined softmax | 4.3e-14 / 1.4e-14 | 8.9e-6 / 1.4e-5 | all identical |

In 32-bit the logits are off by about 1e-6 to 1e-5 and no ranking
changed. That is on random score vectors on a CPU; a GPU's arithmetic
and a student's real scores, which have near-ties, still have to be
checked.

**Still not done in this slice.**

- The solve is still a fixed kernel, by decision.
- No PyTorch conjugate-gradient kernel; `fit` is JAX only.
- The spec still starts from a score vector, not from a
  `student_logit/4` spec.
- Not ported: the gloss term, per-edge corrections, the two-leak mix,
  the unscored loss, the nonlinear leak. None of them was chosen by
  the tests.
- The standardization constants of the softmax are facts in the spec;
  nothing computes them from fit data yet.

### Memory at a million folders: a plan

The tree kernel holds whole score vectors, so its memory is items ×
folders × bytes × a small factor (about five arrays live at once: the
right-hand side, the two elimination arrays, the voltages, the
result).

| Folders | Bytes per item, 32-bit, 5 arrays | Items that fit in 6 GB (leaving a third free) |
| --- | --- | --- |
| 6,174 | 0.12 MB | about 32,000 |
| 100,000 | 2 MB | about 2,000 |
| 1,000,000 | 20 MB | about 200 |

So a million folders fits for a couple of hundred items at a time,
for inference. Four things make it practical, in the order to do
them:

1. **32-bit and chunks of items.** No code change beyond the dtype
   and a loop; `gpu_check.py --scale` measures where it stops.
2. **Do not differentiate by unrolling.** Reverse-mode through the
   level loop keeps every level's intermediate, so memory is
   multiplied by the number of levels (15 here, 25 on a random tree
   of 100,000). The gradient of a linear solve is one more solve
   with the same matrix; the conjugate-gradient kernel already does
   it that way (`custom_linear_solve`), and the tree kernel should be
   wrapped the same way before training at scale.
3. **Sparse input, local solve.** A student will not score a million
   folders densely. With the top few hundred scores as input, solve
   on the union of their neighbourhoods and replace everything cut
   off by a shunt to ground, which is the bounded form already
   specified in `docs/design/LOCAL_GROUNDED_DIFFUSION.md`. Memory
   then scales with the neighbourhood, not the tree. This is the
   real answer at a million folders and is not written.
4. **Return the top N only**, so the full result never leaves the
   device.

One caution about depth: the kernel does one scatter per tree level,
and levels run one after another. A deep, narrow tree gives many small
steps and little parallel work. That is a speed matter, not a memory
one, and `gpu_check.py` reports the number of levels with its timings.

### What still needs a GPU

Nothing here ran on a GPU. Three things remain, all with
`prolog/gpu_check.py`, which needs SWI-Prolog 9, SciPy, and JAX and/or
PyTorch built for the GPU. It prints the device it found and says so
if it found none. From the repository root:

```bash
# 1. 32-bit behaviour and both kernels on the device, random tree of 6,174 folders
python prototypes/embedding_student_sweep/prolog/gpu_check.py \
    --batch 2128 --out gpu_check.json

# 2. the same on the real folder tree (needs the fixture; see Reproduce, step 1)
python prototypes/embedding_student_sweep/prolog/gpu_check.py \
    --data /tmp/fixture.npz --batch 2128 --out gpu_check_real.json

# 3. memory at scale: 10,000 / 100,000 / 1,000,000 folders, batches 1 to 512,
#    stopping each series at the first failure
python prototypes/embedding_student_sweep/prolog/gpu_check.py \
    --scale --out gpu_scale.json

# also worth running there, on CPU or GPU: the full parity check
python prototypes/embedding_student_sweep/prolog/check_parity.py --out parity.json
```

What to read in the output:

- **1 and 2:** for each variant, backend and precision, the time per
  call, the largest logit error against the 64-bit CPU reference, and
  whether the top-1, top-10 and top-50 sets are unchanged. The
  question is whether 32-bit on the GPU changes any ranking; on the
  CPU it did not.
- **3:** the largest batch that fits at each size, per backend and
  precision, with PyTorch's peak memory. JAX preallocates most of the
  GPU by default, so its peak is not reported; set
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` to see real use in
  `nvidia-smi`.

Two things to know before running on the PC: JAX has no GPU build for
native Windows (it needs WSL2 or Linux; PyTorch runs on either), and
the random score vectors in runs 1 and 3 are not a student's. A run on
real student scores needs the checkpoints, which are not in the
repository.

### Lowering: what to build, and the array operations in use

A design note, asked for after the second slice. No code.

**The question.** What lowering gives the most flexibility for the
effort when writing the Prolog, and what do the current tasks need?

**Recommendation: a small vocabulary of array operations in three
tiers, and nothing that lowers a loop.**

1. *Elementwise expressions.* A rule whose body binds per-row inputs
   and ends in one `is`. This exists (both generators here, and the
   declarative-model generators on `main`).
2. *Declared whole-array steps*, each one goal with a fixed meaning:
   gather by an index relation, segment sum (scatter-add) by an index
   relation, a reduction along an axis (sum, mean, max, logsumexp,
   top-k), a matrix product, a softmax. A model is a short chain of
   these between elementwise rules. This is the new part, and it is
   small: each goal maps to one call in JAX and one in PyTorch.
3. *Named kernels.* Anything with a loop or a schedule (the tree
   elimination, the hop kernel's two passes, conjugate gradients) is
   declared by name, as `solve(leaky_laplacian)` and `hop(...)` are
   now, and implemented once per backend.

Why this and not full Prolog semantics: every model written in this
work is a composition of tier-1 and tier-2 steps plus at most two
kernels. Tier 2 costs perhaps a dozen goal forms. Lowering recursion
(the tree passes are recursive in the SWI reference) would mean
deriving a level schedule and proving the two passes independent
within a level, which is a compiler project for one kernel that is
already written and checked.

Why not kernels only: the parts that change between experiments are
the elementwise rules and how they are wired (which leak, which
readout, which features into the softmax). Those were changed dozens
of times in the tests. The solve was never changed.

**The array operations the current tasks use**, from the code as it
stands (`model.py`, `reranker_runtime.py`). "Generated" means emitted
from Prolog clauses today; "runtime" means hand-written Python the
generated module calls.

| Operation | Student | Training | Hop kernel | Combined softmax | Leaky solve | Today |
| --- | --- | --- | --- | --- | --- | --- |
| Elementwise arithmetic, `**`, `exp`, `log`, clamp | cosine score, `w·log((1+cos)/2)` | hinge, penalties | `r·x` | log, standardize, weighted sum | conductance, leak, readout, prior | **generated** for the re-ranker rules and for the #4487-style student; the softmax sum is runtime |
| Gather by index (rows of a table, or edge ends) | `val[idx]`, the top-k heads | true folder's logit | parent of each folder in a level | | degrees at both ends of an edge; parent per level | runtime |
| Scatter-add / segment sum by index | | | children into parents, per level | | children into parents, per level; edges into folders (conjugate gradients) | runtime |
| Scatter-set by index | | | a level's results | | a level's voltages | runtime |
| Reduction along an axis: sum, mean | L2 norm | mean over items | | | mean conductance, mean leak (the two `normalize/2`) | runtime; `normalize/2` is declared but its mean is computed by the runtime |
| Top-k along an axis | k nearest heads | N-th best other folder (margin) | | | | runtime |
| Softmax / log-softmax / logsumexp | routing weights | cross-entropy, KL to the teacher | | (the final softmax is implied by the loss) | | runtime |
| Matrix product, einsum | `q @ keys`, `vq @ titles`, mixing `bk,bkd->bd` | Gram penalty on keys | | | | runtime (student is hand-written JAX) |
| Mask / where | | exclude the true folder | | | | runtime |
| A fixed loop over tree levels | | | two passes | | two passes | kernel |
| A while loop to convergence | | | | | conjugate gradients | kernel |
| Reverse-mode gradient, implicit gradient of a solve | | all of it | | | implicit rule for conjugate gradients | backend |
| Update and clamp | | SGD step, constraints | | | | runtime, driven by generated `PARAMS` and `LEARNING_RATE` |

**What tiers 1 and 2 would cover, and what they leave out.**

| Need | Covered by tiers 1 and 2 | Left to a kernel or the backend |
| --- | --- | --- |
| Student (top-k mixing layer) | all of it: two matrix products, a top-k, a softmax, a gather, an einsum, an elementwise score | nothing |
| Training | the objectives (margin, cross-entropy, KL, L2, the Gram penalty) | the gradient and the optimizer, which stay with the backend |
| Combined softmax | all of it | its two inputs come from the kernels |
| Leaky solve | conductances, leaks, both normalizations, readouts, prior; and the matrix-vector product inside conjugate gradients | the elimination on the tree, and the iteration |
| Hop kernel | the normalization | the two passes |

So the same dozen operations cover the student, the objectives and the
combination, which are the parts still hand-written, and the two
kernels stay as they are.

**What to do first, by need.** The largest hand-written piece that
changes between experiments is the student (`model.py`): matrix
product, top-k, softmax, gather. Lowering those four plus the
reductions would let the student that feeds this re-ranker be declared
in Prolog, which the embedding-student proposal already asks for, and
would join the two specs. The next is `normalize/2` and the softmax
combination, which are a mean and a weighted sum. Gather and segment
sum over an edge relation come third; they are what a new graph kernel
would be written from.

**One thing to settle before building it:** how an index relation is
named. Gather and segment sum need "the parent of each folder" or "the
two ends of each edge" as arrays in a fixed order. Today the order is
implicit (folder IDs ascending) and written twice, in the SWI
reference and in the check script. It should be one declaration that
both sides read.

## Array steps in Prolog: plan, written before the code

This section was committed before any of the code it describes.

**Goal.** Build tier 2 of the lowering note: a small set of array
goals that a spec rule may call, each with one meaning in SWI-Prolog
and one call in JAX and in PyTorch. A model is then a rule whose body
is a chain of these goals. The same clause is run by the SWI reference
and lowered by the generator, as the existing specs do for scalar
expressions. The solve and the hop kernel stay named kernels.

**1. Axes and index relations, declared once.**

    axis(folder, folder/1).          % members, in the order the data gives them
    axis(edge,   edge/2).            % one member per solution
    index(edge_u, edge, folder, arg(1)).   % for each edge, a folder
    index(edge_v, edge, folder, arg(2)).

The SWI side builds every axis and index from these and writes them
to one JSON file; the Python side reads that file and builds nothing
itself. Order is therefore defined in one place. A check confirms the
arrays match the ones the test scripts build by hand.

**2. The array goals.** Arrays are nested lists in SWI and tensors in
the backends; the last axis is the one acted on.

| Goal | Meaning |
| --- | --- |
| `ew(Out, Expr)` | elementwise arithmetic over arrays and scalars; a per-row vector is written `col(V)` |
| `matmul_t(A, B, C)` | every row of A dotted with every row of B |
| `reduce(Op, A, R)` | sum, mean, max, logsumexp or norm along the last axis |
| `softmax(A, S)`, `log_softmax(A, S)` | along the last axis |
| `top_k(A, K, Values, Indices)` | the K largest along the last axis; ties to the lower index |
| `gather_rows(Table, Indices, Out)` | rows of a table picked by an index array |
| `mix(W, T, Out)` | weighted sum of picked rows (`bk,bkd->bd`) |
| `take(A, I, Out)` | one element per row, by an index per row |
| `mask_out(A, I, Value, Out)` | the same array with that element replaced |
| `gather(A, index(Name), Out)` | along the last axis by an index relation |
| `segment_sum(A, index(Name), Out)` | sum into the target axis of an index relation |
| `kernel(Name(Args...), Out)` | a named kernel: `solve_leaky`, `hop` |
| `param/2`, `setting/2`, `input/2`, `ones(Axis, Out)` | where values come from |

**3. What is written with them.**

- *The student*, the top-k mixing layer of `model.py`: unit keys,
  cosine to the keys, top-k heads, routing softmax, mixed value
  vector, cosine to the folder titles, the clipped log score. Checked
  against `model.logits` on a trained checkpoint's parameters.
- *The objectives*: the top-N margin and cross-entropy, checked
  against `model.top_n_margin` and the reference.
- *The re-ranker's wiring*: degrees as a segment sum over the edge
  relation, conductances by gathering the degrees at both ends, both
  normalizations as means, the leak shapes, the solve as a kernel, the
  readout, the prior, and the combined softmax. Checked against the
  first two slices' reference, which were checked against the tests.
- *Student and re-ranker joined*: one rule from query vectors to
  re-ranked logits.

**Checks and tolerances.** SWI, JAX and PyTorch against the NumPy or
hand-written JAX reference: 1e-9 in 64-bit on the re-ranker, and 1e-6
on the student's logits, because the checkpoint's parameters are
32-bit and the hand-written student runs in 32-bit. Top-k indices must
be identical. The SWI reference runs on a few items only (it is
Prolog over lists, about a second per item on the real tree).

**Not in this slice.** Gradients through the array goals are the
backend's; `fit` from the second slice is reused, not regenerated.
Shapes are not checked statically; a wrong shape is an error at run
time in all three.

### Array steps in Prolog: results

Files in `prolog/`; nothing under `src/` was changed.

| File | What it is |
| --- | --- |
| `model_spec.pl` | axes and index relations; the student; two objectives; the re-ranker's network; five re-rankers; student and re-ranker joined |
| `array_steps.pl` | the array goals in SWI-Prolog, the spec loader, the export of axes and indices |
| `array_gen.pl` | lowers every rule to one Python function, every body goal to one line |
| `array_runtime.py` | the table of operations for JAX and for PyTorch; the two named kernels |
| `array_eval.pl`, `check_arrays.py` | run rules in the SWI reference; the three-way check |

**1. Order is declared once.** `axis/2` names an axis and the data
predicate that lists its members; `index/4` names a relation between
two axes; `tree/3` names the tree the kernels run on. The SWI side
builds every position from these and writes them to a JSON file, and
the Python side builds its tensors from that file and nothing else. In
the check the folders and the edges are handed to Prolog in a shuffled
order, the reference is computed in the original order, and the two
agree only because the positions travel through the declaration.

**2. The array goals**, 16 of them: `ew`, `matmul_t`, `reduce` (sum,
mean, max, min, norm, logsumexp), `softmax`, `log_softmax`, `top_k`,
`gather_rows`, `mix`, `take`, `mask_out`, `gather`, `segment_sum`,
`kernel` (solve, hop), and `param`, `data`, `ones`. A rule may also
call any other rule of the spec.

**3. What is now written in Prolog and lowered**, 20 rules:

| Part | Rules |
| --- | --- |
| The student (top-k mixing layer) | `unit`, `student_logits`: 12 goals, the same steps as `model.logits` |
| Objectives | `margin_loss`, `cross_entropy_loss` |
| The network | `degree` (a segment sum over edges), `conductance` (gather at both ends, two means), `leak` for three kinds, `prior` |
| Re-rankers | `laplace_default`, `laplace_plain`, `laplace_degree_leak`, `laplace_item_leak_voltage`, `hop_score`, `rerank_default`, `rerank_combined` (the softmax combination) |
| Joined | `filed` (query vectors to re-ranked logits), `filed_loss` |

One generated module serves both backends: each goal is a call on a
context whose table is JAX or PyTorch. This is simpler than the plan,
which had one module per backend, and it means a new goal is one line
in the generator and one entry in each table.

**Parity** (`check_arrays.py`). Largest absolute difference from the
reference: the hand-written student `model.logits` and
`model.top_n_margin`, and the NumPy/SciPy reference of the earlier
slices.

| Group | Cases | SWI | JAX | PyTorch | Tolerance |
| --- | --- | --- | --- | --- | --- |
| Student, random problem (300 folders, 20 heads, k = 12) | 1 | 8.9e-15 | 0 | 5.3e-15 | 1e-9 |
| Network: degree, conductance, three leaks | 5 | 1.4e-14 | 3.6e-15 | 4.4e-16 | 1e-9 |
| Re-rankers: default, degree leak, item-count voltage, hop, combined softmax | 5 | 2.8e-14 | 1.4e-14 | 2.8e-14 | 1e-9 |
| Student then re-ranker, and its loss | 2 | 8.9e-15 | 1.8e-15 | 3.6e-15 | 1e-9 |
| Objectives | 2 | 0 | 4.4e-16 | 0 | 1e-9 |
| **Trained student, real data**: 64 test items × 6,174 folders, 64-bit | 1 | (below) | 0 | 2.1e-14 | 1e-9 |
| The same in SWI: 2 items × 300 folders | 1 | 1.4e-14 | | | 1e-9 |
| The same in 32-bit against the 32-bit hand-written student | 1 | | 0 | 7.6e-6 | 1e-3 |
| Trained student then re-ranker, real tree | 1 | | 7.1e-15 | 2.0e-14 | 1e-9 |

All pass. The lowered student gives exactly the hand-written
student's numbers in JAX (difference 0), because it lowers to the same
calls. The top-10 folders are identical for every item in JAX and
PyTorch, in 64-bit and in 32-bit. The gradient of the joined loss with
respect to all student parameters agrees between JAX and PyTorch to
3e-16 and with a finite difference to nine digits. Numbers are in
`results_prolog_arrays.json`.

**What is generated now, and what is still hand-written.**

| | Generated from Prolog | Still hand-written |
| --- | --- | --- |
| Student | all of it | nothing |
| Objectives | margin, cross-entropy | KL to the hop teacher, the Gram penalty on keys, L2 (each is two or three goals; not written) |
| Network and readouts | all of it, including both normalizations | nothing |
| Combined softmax | all of it | the standardization constants are omitted here (weights only); computing them from fit data is not written |
| Solve, hop kernel | the call | the kernels themselves, by decision |
| Graphs that are not trees | | the conjugate-gradient kernel is not in the context's table yet (it exists in `reranker_runtime.py`, JAX only) |
| Training | the loss, and its gradient through the backend | the update loop; parameters are a dict passed in, not `param/2` + `init/2` declarations in this spec |
| Data | axes, indices, the tree | turning the caller's arrays into axis order (the check script does it) |

**Things to know.**

- *Two spec styles now exist in `prolog/`.* `reranker_spec.pl` (first
  two slices) declares the re-ranker by scalar rules per edge and per
  folder with a fixed pipeline; `model_spec.pl` writes it as array
  steps. The second covers everything the first does except
  conjugate gradients and the `param/2` table, and is the one to keep.
  They agree with the same reference, so they agree with each other.
- *The SWI reference is slow by design*: lists and exact arithmetic.
  On the real data it was run on 2 items and 300 folders only; its
  time on the full tree was not measured. It is for checking, not for
  running.
- *Ties in top-k* go to the lower index in SWI and JAX; PyTorch does
  not promise an order. No tie occurred in the checks.
- *Shapes are not checked statically.* A wrong shape is a run-time
  error on all three sides, and the three do not always fail the same
  way: a per-row vector must be written `col(V)`, and forgetting it
  can broadcast silently in the backends where SWI raises an error.

**What needs a GPU.** Nothing new in kind. The array-step module has
not been run on a GPU; the check takes a device:

```bash
python prototypes/embedding_student_sweep/prolog/check_arrays.py \
    --torch-device cuda --out arrays_gpu.json
```

JAX uses the GPU by itself when built for it. With `--data
/tmp/fixture.npz --ckpt <a checkpoint>` it also runs the trained
student; the checkpoints are not in the repository.

## Lowering the remaining hand-written pieces: plan, written before the code

This section was committed before any of the code it describes.

Seven items, each decided here as do or defer. The solve and hop
kernels stay hand-written, and loops are still not lowered into
backend-specific code.

| Item | Decision | How |
| --- | --- | --- |
| KL, Gram and L2 loss terms | do | rules over the existing goals; one new goal, `strict_upper/2`, for "pairs i < j". With them the whole training loss of `model.py` is a rule, checked against `model.loss` |
| Declared parameters | do | `param(Name, Shape, Constraint)` with the shape as a list of axes and constraints `signed`, `nonneg`, `unit_rows`; emitted as a table; the runtime checks given values against it and applies the constraints after a step |
| The update loop, with the backend optimizers | do | `optimizer(adam)` or `optimizer(sgd)`, `learning_rate(Param, X)`, `train(LossRule)`; the runtime's `fit` calls optax for JAX and `torch.optim` for PyTorch. Checked step by step against the hand-written Adam of `sweep.py` |
| Standardization constants | do | rules `mean_all/2` and `sd_all/2`; the combined softmax takes the constants as data, computed by those rules on fit rows. Checked against `softmax_features.py`'s formula |
| Caller's arrays into axis order | do | the export now carries each axis's member IDs; the runtime gets `positions(axis, ids)` and `reorder(axis, array, ids)` from them, and the check script stops doing this by hand |
| Conjugate gradients in the new table | do | `kernel(solve_leaky_graph(Cond, Leak, Q, index(U), index(V)), X)` over a declared edge axis; JAX (the existing kernel) and a PyTorch version; the SWI side by dense elimination on small graphs |
| Static shape checks | do | every array gets a shape made of axis names; `signature/2` declares the shapes of a rule's inputs; the generator infers the rest goal by goal with the backends' broadcasting rule and refuses a spec whose shapes do not fit. A deliberately broken spec (a missing `col`) must be refused |

**Checks.**

- The full training loss (KL + margin + λ · key penalty) against
  `model.loss`, in SWI on a small problem and in both backends on the
  trained checkpoint: 1e-9.
- Five Adam steps with projection, lowered loss and backend
  optimizer, against `sweep.py`'s hand-written step: parameters equal
  to 1e-9 in 64-bit, JAX and PyTorch.
- Standardization constants and the standardized softmax against the
  NumPy formula: 1e-9.
- The graph solve with extra edges against the sparse factorization:
  1e-8 for the iterative backends, 1e-9 for SWI.
- Reordering: the earlier checks rerun with IDs handed over in
  shuffled order and the runtime doing the reordering.
- Shape check: the committed spec passes; the broken variant is
  refused with a message that names the goal.

**GPU.** Nothing here needs a GPU to check. The same
`check_arrays.py --torch-device cuda` run covers the new pieces.

### Lowering the remaining hand-written pieces: results

Files in `prolog/`; nothing under `src/` was changed. All seven items
were done.

| Item | Done | What it is now |
| --- | --- | --- |
| KL, Gram and L2 loss terms | yes | rules `kl_loss`, `key_penalty`, `l2`, and `training_loss`, which is the whole loss of `model.py` (KL + margin + λ · key penalty). One new goal, `strict_upper/2` |
| Declared parameters | yes | `param(Name, Shape, Constraint)`; emitted as a table; values are checked against the declared axes in SWI and in the runtime; constraints `nonneg` and `unit_rows` are applied after each step |
| Update loop with backend optimizers | yes | `optimizer(adam)`, `learning_rate(Param, X)`, `train(Rule)`; `fit` calls optax for JAX and `torch.optim` for PyTorch |
| Standardization constants | yes | rules `mean_all`, `sd_all`; `rerank_standardized` takes the six constants as data |
| Caller's arrays into axis order | yes | the export carries each axis's member IDs; `positions` and `reorder` on the context; the check hands over arrays in ID order and no longer permutes them itself |
| Conjugate gradients in the table | yes | `kernel(solve_leaky_graph(Cond, Leak, Q, index(U), index(V)), X)` over a declared edge axis: JAX (implicit gradient), a new PyTorch version (gradient by backpropagation through the iterations), SWI by dense elimination |
| Static shape checks | yes | `signature/2` and `data_shape/2`; the generator infers every shape and refuses a spec that does not fit |

The spec now has 30 rules and 17 array goals.

**Parity** (`check_arrays.py`), largest absolute difference from the
reference:

| Group | Cases | SWI | JAX | PyTorch | Tolerance |
| --- | --- | --- | --- | --- | --- |
| Loss terms and the full training loss, against `model.query_kl`, `model.key_overlap`, `model.loss` | 3 | 1.3e-15 | 8.9e-16 | 2.7e-15 | 1e-9 |
| Standardization: both constants and the standardized softmax | 3 | 2.4e-15 | 1.8e-15 | 1.8e-15 | 1e-9 |
| Graph with 7 extra edges, against the sparse factorization | 1 | 7.1e-15 | 2.4e-10 | 2.4e-10 | 1e-8 |
| Training loss on the trained checkpoint, 64 real items, against `model.loss` | 1 | | 4.4e-16 | 1.3e-15 | 1e-9 |
| The earlier groups (student, network, re-rankers, joined, objectives), now with the runtime doing the reordering | 15 | 1.4e-14 | 2.1e-14 | 1.4e-14 | 1e-9 |

**The update loop.** Five Adam steps with per-parameter learning rates
and the projection, on the lowered training loss, against the
hand-written step of `sweep.py`:

| Backend | Optimizer used | Largest parameter difference after 5 steps | Loss |
| --- | --- | --- | --- |
| JAX | `optax.adam` | 1.1e-16 | 7.359366 → 7.020399 |
| PyTorch | `torch.optim.Adam` | 1.1e-16 | 7.359366 → 7.020399 |

So the lowered loss with the backend's own optimizer retraces the
sweeps' training step exactly, in both backends.

**Static shapes.** For the twelve rules with a signature the
generator infers the result shapes (for example `student_logits` →
`[item, folder]`, `training_loss` → a number) and writes them into the
module. A copy of the spec with one `col(...)` removed is refused at
generation time:

    in unit, goal ew(A,B/C): shapes_do_not_broadcast([head,dim],[head],
    a per-row vector must be written col(V))

That closes the gap noted before, where the same mistake raised an
error in SWI but could broadcast silently in a backend. What the check
does not do: it knows axis names, not sizes, so two different axes of
equal size are told apart but a wrong size inside one axis is still a
run-time error; and a rule with no signature that nothing else calls
is not checked.

**What is still hand-written, and why.**

| Piece | Why it stays |
| --- | --- |
| The tree solve and the hop kernel | by decision: loops over tree levels, one implementation per backend |
| The conjugate-gradient iterations | a loop; the *call* is now a goal |
| Epochs, batches, held-out selection and saving checkpoints (the rest of `sweep.py`) | control flow around `fit`, not array work; #4487 declares batches and is the place for it |
| Initial values of the tensors (k-means centroids for the keys) | data preparation; they arrive as values and are checked against the declared shapes |
| The k = 0 baseline, the learned routing temperature and its bounds | variants the tests did not keep |
| The older `reranker_spec.pl` path | superseded; kept because the first two slices' checks run on it |

**GPU.** Nothing here needed a GPU to check, and nothing has run on
one. The command is unchanged and now covers these pieces too:

```bash
python prototypes/embedding_student_sweep/prolog/check_arrays.py \
    --torch-device cuda --out arrays_gpu.json
```

Two things are worth a GPU look when it runs: the PyTorch
conjugate-gradient kernel backpropagates through its iterations, so
its memory grows with the iteration count; and the update loop has
only been compared in 64-bit.

## Lowering the solve and the hop kernel: plan, written before the code

This section was committed before any of the code it describes.

**Sizing.** Both kernels are two passes over the tree's levels, and
within a level every folder is independent. So neither needs general
loop lowering. One declared construct covers both: a *sweep* over the
tree's levels whose step is an ordinary spec rule.

    sweep_up(State0, Data, Rule, State)
        deepest level first: for the edges of a level,
        State[parent] += Rule(State[child], Data...)
    sweep_down(State0, Data, Rule, State)
        shallowest level first: for the edges of a level,
        State[child] = Rule(State[parent], Data...)

`Data` is a list of `node(X)` (an array over folders, taken at the
level's children), `edge(C)` (an array over the tree's edges, taken at
the level's edges) or a number. The step rule is elementwise over the
edges of one level, so it is written with `ew/2` like any other rule.

That is modest: two goals, one loop each in the SWI reference and in
the two backend tables, built from the gather and scatter the tables
already have. The level schedule is derived from the declared tree in
SWI and exported with the indices, so it too is defined once. So it is
being built.

**The kernels as rules.**

- *Solve:* the diagonal `a` by one upward sweep, the right-hand side
  `b` by a second upward sweep that reads the finished `a`, then one
  downward sweep for the voltages. Three sweeps where the hand-written
  kernel does two (it updates `a` and `b` together); a sweep carries
  one array, which keeps the construct simple.
- *Hop:* one upward and one downward sweep.

**Checks.**

- Values against the hand-written kernels in JAX and PyTorch, and
  against the SWI kernels: 1e-9, random tree and real tree.
- Gradients with respect to the conductances, the leaks and the
  input, lowered against hand-written: 1e-9 relative.
- The default re-ranker and the hop score rewritten on the lowered
  kernels give the same logits as before.
- Time per call on the CPU for both forms, so the cost of three
  sweeps instead of two is known.

**What this does not do.** Conjugate gradients stay a kernel: its loop
runs until a tolerance is met, which a fixed sweep cannot express. And
the sweep is specific to trees; it is not general recursion.

### Lowering the solve and the hop kernel: results

It was modest, so it was built. Files in `prolog/`; nothing under
`src/` was changed.

**What was added.** Two goals, `sweep_up/4` and `sweep_down/4`: a pass
over the levels of the declared tree whose step is an ordinary spec
rule, elementwise over the edges of one level. Each is one loop in the
SWI reference and one in each backend table (a gather, the rule, a
scatter). The level schedule is derived from the declared tree in SWI
and exported with the indices, so the backends do not compute it.

With them the two kernels are rules in `model_spec.pl`:

| Rule | Goals | Step rules |
| --- | --- | --- |
| `solve_leaky_lowered(Cond, Leak, Q, V)` | two segment sums, three sweeps, two `ew` | `eliminate_diagonal`, `eliminate_rhs`, `back_substitute`, one `ew` each |
| `hop_lowered(W, R, H)` | two sweeps | `hop_up`, `hop_down`, one `ew` each |

The shape checker covers the sweeps: the state must end in the tree's
folder axis, node and edge data in theirs, and the step rule's result
must fit one level.

**Parity** (`check_sweeps.py`), largest absolute difference. The
reference is the sparse factorization for the solve and
`tree_two_pass.tree_sum` for the hop kernel, with arbitrary positive
conductances and leaks.

| Rule | Random tree, 300 folders: SWI / JAX / PyTorch | Real tree, 6,174 folders, 15 levels: SWI / JAX / PyTorch | Lowered minus hand-written kernel, real tree: JAX / PyTorch |
| --- | --- | --- | --- |
| `solve_leaky_lowered` | 6.9e-18 / 8.7e-18 / 8.7e-18 | 8.7e-19 / 8.7e-19 / 8.7e-19 | 4.3e-19 / 4.3e-19 |
| `hop_lowered` | 1.0e-17 / 6.9e-18 / 6.9e-18 | 1.7e-18 / 2.6e-18 / 2.6e-18 | 0 / 0 |
| `rerank_default_lowered` (logits) | 8.9e-15 / 1.8e-15 / 1.8e-15 | 1.3e-13 / 7.1e-15 / 7.1e-15 | 3.6e-15 / 3.6e-15 |
| `hop_score_lowered` | 6.9e-18 / 3.5e-18 / 3.5e-18 | 8.7e-19 / 6.5e-19 / 6.5e-19 | 0 / 0 |

All pass at 1e-9. The hop kernel is identical to the hand-written one
to the last bit, the solve to rounding. In SWI the lowered rules agree
with SWI's own kernels to 1e-14.

**Gradients**, of a weighted sum of the result, lowered against
hand-written, largest relative difference on the real tree:

| | Conductances | Leaks | Input | Hop kernel, input |
| --- | --- | --- | --- | --- |
| JAX | 2.5e-16 | 1.2e-16 | 2.2e-16 | 0 |
| PyTorch | 3.4e-16 | 2.5e-16 | 2.2e-16 | 0 |
| JAX against PyTorch, lowered | 1.7e-16 | 1.2e-16 | 0 | |

**Time per call on the CPU**, 256 items on the real tree:

| | Hand-written | Lowered |
| --- | --- | --- |
| JAX, solve | 54.0 ms | 35.5 ms |
| JAX, hop | 32.6 ms | 32.7 ms |
| PyTorch, solve | 84.5 ms | 62.2 ms |
| PyTorch, hop | 48.2 ms | 51.1 ms |

The lowered solve is not slower for doing three sweeps instead of two;
it is about a third faster. The diagonal does not depend on the input,
and written as its own sweep it is computed once for all items, where
the hand-written kernel carries it per item. These are single CPU
runs of five calls each, so read the direction, not the digits.

**What this changes.**

- The solve and the hop kernel are now generated from Prolog like
  everything else. `kernel(solve_leaky(...))` and `kernel(hop(...))`
  remain in the table and the earlier rules still call them; the
  `_lowered` rules sit beside them and give the same numbers. Switching
  the earlier rules over is a one-line change each and was not made, so
  that the earlier checks keep testing what they tested.
- What is left as a hand-written kernel is conjugate gradients alone,
  whose loop runs to a tolerance.
- The sweep is a tree construct, not general recursion. A new
  recurrence over tree levels (for example a sum over ancestors) can
  be written with it; a loop of another shape cannot.

**GPU.** Not run on one. The lowered forms use the same gather and
scatter calls as the hand-written kernels, so nothing new in kind:

```bash
python prototypes/embedding_student_sweep/prolog/check_sweeps.py \
    --torch-device cuda --out sweeps_gpu.json
```

Whether the lowered solve is also faster on a GPU is worth reading
off that run. Both forms do three scatters per level in total; the
lowered one does the diagonal's on a single vector and not per item.

## Conjugate gradients over a lowered operator: plan, written before the code

This section was committed before any of the code it describes.

**What changes.** Today `kernel(solve_leaky_graph(...))` hides two
things in Python: the matrix-vector product of the leaky system and the
conjugate-gradient loop. The product is gather and segment sum over
the edge relation, which the spec can already say. So:

1. The product becomes a spec rule, `leaky_matvec(X, Cond, Leak, Y)`,
   and the preconditioner's diagonal another, `leaky_diagonal`.
2. A generic goal names the solver and takes the rule:

       solve_cg(Rule, Args, Diagonal, B, X)

   X with `Rule(X, Args...) = B`, for a symmetric positive-definite
   operator, preconditioned by `Diagonal`. Nothing in it is about
   graphs.
3. The backend templates shrink to the loop alone: JAX passes the
   lowered rule to `jax.scipy.sparse.linalg.cg` (gradient by the
   implicit rule, as before); the PyTorch loop takes the rule as its
   operator and loses its own copy of the product. The SWI reference
   gets the same loop over lists, so the lowered operator is run there
   too.

**Checks.** `rerank_graph_cg`, the re-ranker on a graph with extra
edges written this way, against the sparse factorization (1e-8 for all
three, since all three now iterate), against the existing
`solve_leaky_graph` kernel, and its gradients between JAX and PyTorch
and against the existing kernel. The product rule alone is also checked
against the sparse matrix (1e-9). The shape checker must accept the
rule and refuse a product whose result does not match its input.

**Not changed.** The loop is still a template per backend: its length
depends on the numbers, so it is not a declared sweep. The existing
kernel stays for the earlier checks.

### Conjugate gradients over a lowered operator: results

Files in `prolog/`; nothing under `src/` was changed.

**What was added.**

- Rules in `model_spec.pl`: `leaky_matvec(X, Cond, Leak, Y)` (two
  gathers, two segment sums, two `ew`), `leaky_diagonal`,
  `solve_leaky_cg`, and `rerank_graph_cg`.
- A generic goal, `solve_cg(Rule, Args, Diagonal, B, X)`, for any
  symmetric positive-definite operator given as a rule.
- Behind it: on JAX the built-in `jax.scipy.sparse.linalg.cg`, wrapped
  in JAX's `custom_linear_solve` so the gradient is one more solve; on
  PyTorch, which has no built-in, a 14-line loop that takes the
  operator as an argument; in SWI the same loop over lists.

The PyTorch template is shorter than the kernel it replaces because it
no longer contains the product or the diagonal: both now come from the
spec.

**Checks** (`check_arrays.py`, graph with 7 extra edges), largest
absolute difference:

| Case | SWI | JAX | PyTorch | Tolerance |
| --- | --- | --- | --- | --- |
| The lowered operator applied once, against the sparse matrix | 2.2e-16 | 5.6e-17 | 5.6e-17 | 1e-9 |
| `rerank_graph_cg`, against the sparse factorization | 7.0e-11 | 2.4e-10 | 2.4e-10 | 1e-8 |
| `rerank_graph`, the existing kernel, for comparison | 7.1e-15 (dense elimination) | 2.4e-10 | 2.4e-10 | 1e-8 |

Gradient of a weighted sum of the logits with respect to the edge
exponent, through the solve:

| | Lowered operator | Existing kernel |
| --- | --- | --- |
| JAX | +1.4436471220e+01 | +1.4436471220e+01 |
| PyTorch | +1.4436471221e+01 | +1.4436471221e+01 |

The four agree to ten digits. The shape checker accepts the operator
rule and refuses one whose result does not have the shape of its
input.

**What is hand-written now.** The conjugate-gradient loop in PyTorch
and in SWI (the algorithm itself, with no knowledge of the problem),
and nothing on JAX. The earlier `solve_leaky_graph` kernel remains for
the earlier checks; `rerank_graph_cg` gives the same numbers.

**Not measured.** Speed, and memory of the PyTorch gradient, which
still goes back through every iteration. Both belong to the GPU run:
`check_arrays.py --torch-device cuda`.

## The implicit gradient in PyTorch, and a declared loop: plan, written before the code

This section was committed before any of the code it describes.

**1. The gradient of a solve as one more solve, in PyTorch.** JAX
already does this through `custom_linear_solve`. PyTorch gets the same
result with a small autograd function: solve without recording
anything; form the residual `b - A x` with gradients on (its value is
about zero); add a term that is zero going forward and, going
backward, solves the same system for the incoming gradient. The
gradient that comes out is `A^-1 (db - dA x)`, the exact one, and
nothing from the iterations is kept. `solve_cg` in PyTorch switches to
it.

**2. A declared loop.** Three small additions to the array goals:

- `pack(List, S)` and `unpack(S, List)`, so a loop can carry several
  arrays as one state;
- `iterate(Step, State0, Args, until(Stop, StopArgs), Max, State)`:
  repeat `State := Step(State, Args...)` until `Stop(State,
  StopArgs...)` is at most 0, or `Max` steps. JAX: `lax.while_loop`;
  PyTorch and SWI: a plain loop;
- `linear_solve(Operator, OpArgs, Solver, B, X)`: X is what the rule
  `Solver(OpArgs..., B, X)` computes, declared to be the solution of
  `Operator(X, OpArgs...) = B` for a symmetric operator. The value
  comes from the solver; the gradient comes from the declaration (one
  more solve), in both backends. This is what keeps the gradient out
  of the loop however the loop is written.

With these, conjugate gradients itself is written in the spec:
`cg_start`, `cg_step`, `cg_residual`, `solve_leaky_iterated`, and
`rerank_graph_iterated` on top. After that no numerical loop is
hand-written for the leaky solve on any side; what remains in Python
is the generic `iterate` and the generic implicit-gradient wrapper.

**Decided in advance.**

- JAX's built-in solver stays the default behind `solve_cg`. The
  loop written in the spec is a second route to the same answer, there
  to show the construct and for solvers JAX does not ship.
- The step rule calls `leaky_matvec` by name. Passing an operator rule
  into a step rule would need a higher-order goal; that is left out
  and listed in `prolog/TODO.md`.

**Checks.**

- `rerank_graph_iterated` against the sparse factorization on all
  three sides (1e-8), and against `rerank_graph_cg`.
- Gradients with respect to the edge exponent: PyTorch implicit
  against PyTorch through the loop (the earlier number), against JAX,
  for both `solve_cg` and the spec-written loop.
- Peak memory of the PyTorch gradient, implicit against through the
  loop, measured once on the real tree with extra edges.
- The shape checker accepts the new rules, and refuses a step rule
  whose result does not have the shape of its state.

**Then** `prolog/TODO.md`: what is still missing after this, why, and
how each would be done.

### The implicit gradient in PyTorch, and a declared loop: results

Files in `prolog/`; nothing under `src/` was changed. What is still
open after this is listed, with how each would be done, in
[`prolog/TODO.md`](prolog/TODO.md).

**1. The implicit gradient in PyTorch.** `implicit_solve_torch`, 15
lines: solve with nothing recorded, form the residual with gradients
on, and add a term that is zero going forward and solves the system
once more going backward. `solve_cg` in PyTorch now uses it.

Measured once on the real tree with 153 extra edges, 256 items, CPU
(`measure_cg_memory.py`, each mode in its own process):

| PyTorch gradient | Peak memory above start | Operator applications | Time | Gradient |
| --- | --- | --- | --- | --- |
| Through the iterations (before) | 2,638 MB | 25 | 2.6 s | -932518.32655 |
| Implicit (now) | 276 MB | 50 | 1.8 s | -932518.32655 |

A tenth of the memory, and faster although it solves twice, because
nothing is recorded during either solve. The two gradients agree to
eleven digits.

**2. A declared loop.** Four goals: `pack/2`, `unpack/2`, `iterate/6`
and `linear_solve/5`. With them conjugate gradients is written in the
spec: `cg_start`, `cg_step` (11 goals), `cg_residual`,
`solve_leaky_iterated`, and `solve_leaky_declared`, which states that
the result solves `leaky_matvec` so that the gradient is one more
solve. `iterate` is `jax.lax.while_loop` on JAX and a plain loop in
PyTorch and SWI. The spec now has 50 rules and 24 array goals.
(`cg_step` was changed later; see "Conjugate gradients on a batch with
zero rows".)

**Checks** (`check_arrays.py`, graph with 7 extra edges), largest
difference from the sparse factorization:

| Rule | Loop | SWI | JAX | PyTorch |
| --- | --- | --- | --- | --- |
| `rerank_graph` | hand-written kernel | 7.1e-15 (dense) | 2.4e-10 | 2.4e-10 |
| `rerank_graph_cg` | backend template over the lowered operator | 7.0e-11 | 2.4e-10 | 2.4e-10 |
| `rerank_graph_iterated` | written in the spec | 2.4e-10 | 2.4e-10 | 2.4e-10 |

All within the 1e-8 tolerance.

Gradient with respect to the edge exponent, through the solve:

| Route | JAX | PyTorch |
| --- | --- | --- |
| Earlier kernel | 14.4364712202 | 14.4364712206 (through the loop) |
| `solve_cg` over the lowered operator | 14.4364712202 | 14.4364712204 (implicit) |
| Loop written in the spec, declared as a solve | 14.4364712204 | 14.4364712204 |

All agree to ten digits. JAX differentiates the spec-written loop
without complaint, which it could not do by backpropagation (a
`while_loop` has no reverse mode): the gradient really does come from
the declaration.

The shape checker accepts the new rules and refuses a step rule whose
result does not have the shape of its state (a state packed with one
array missing).

**Where the leaky solve stands.**

| Part | From Prolog | Hand-written |
| --- | --- | --- |
| The operator and its diagonal | yes | |
| The tree solve and the hop kernel | yes, as sweeps | the earlier kernels, still called by the earlier rules |
| Conjugate gradients | yes, with `iterate` | JAX's built-in behind `solve_cg`, kept as the default; a 14-line loop in PyTorch and SWI behind `solve_cg` |
| The gradient of a solve | declared (`linear_solve`) | the generic wrapper: JAX's own, and 15 lines in PyTorch |
| `iterate`, `sweep_up`, `sweep_down` | | the generic loops, one each per side |

No numerical loop specific to this problem is hand-written any more.

## A 16-bit check: plan, written before the code

This section was committed before the code and before any result.

**Why.** Every check so far compared against a 64-bit reference, and
32-bit was looked at once. Half precision halves memory again, which
matters at a million folders, but it keeps about three significant
digits and the solve sums over thousands of folders.

**What is run.** One new script, `prolog/check_precision.py`, on the
module lowered from `model_spec.pl`, so the scripts the PC is running
now are not touched. For JAX and PyTorch, at each precision:

| Precision | What it is |
| --- | --- |
| float64 | the reference |
| float32 | everything in 32-bit |
| float16 | everything in 16-bit |
| mixed 16/32 | the student (matrix products, top-k, gather) in 16-bit; its logits are then widened, and the softmax, the segment sums and the solve run in 32-bit |
| bfloat16 | PyTorch only, everything in bf16. The GTX 1660 SUPER has no bf16 hardware, so on that card this is emulated and is reported for the numbers, not the speed |

**Rules checked:** `student_logits`; `filed` (student, softmax,
default re-ranker); `rerank_default`, `rerank_default_lowered`,
`hop_score` and `rerank_combined` on exact 64-bit scores, so the
re-ranker's own loss of precision is seen apart from the student's.

**Reported**, against 64-bit, per rule, backend and precision:

- the largest logit error, and the largest within the true top 50;
- per item, whether the top-1, the top-10 set and the top-50 set are
  unchanged (the share of items);
- NaN, infinities, and how many logits became minus infinity (a score
  that underflows to zero in 16-bit has no logarithm);
- with a trained checkpoint: hit@10 at each precision;
- the result's dtype, asserted to be the one asked for, since an
  earlier script built weights in 64-bit by mistake;
- time, and on a GPU the peak memory PyTorch allocated.

An operation the CPU build does not support in 16-bit is reported as
such, not skipped silently.

**What would count as usable**, fixed in advance: no NaN; the top-10
set unchanged for at least 99% of items; and hit@10 within 0.5 points
of the 64-bit value on the trained student. Minus infinities far down
the list are acceptable if those two hold.

**Expected, stated in advance.** All-16-bit will probably fail in the
solve: scores below about 6e-8 are zero in 16-bit, and most folders'
scores are below that. The mixed form is the one likely to hold.

### A 16-bit check: results

`prolog/check_precision.py`; the trained KL + margin student (seed 1),
512 real test items, 6,174 folders, on the CPU. Numbers in
`results_prolog_precision_cpu.json`. The other check scripts were not
changed. Every result came back in the dtype that was asked for.

One form was added after the first run, and is marked: **mixed
32/16**, the student in 32-bit and the re-ranker in 16-bit, the
reverse of the planned mixed form.

**The joined rule `filed`** (student, softmax, default re-ranker),
against 64-bit; JAX / PyTorch:

| Precision | Largest logit error | Top-1 same | Top-10 set same | Top-50 set same | hit@10 (64-bit: 80.5) | Logits at minus infinity | Usable by the plan's rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| float32 | 1.2e-5 / 1.3e-5 | 100% / 100% | 100% / 100% | 100% / 100% | 80.5 / 80.5 | 0 | yes / yes |
| float16 | 1.4 / 1.4 | 99.4% / 99.4% | 89.6% / 89.8% | 60.7% / 61.3% | 80.5 / 80.5 | 2,478 / 2,584 | no / no |
| mixed 16/32 (student 16-bit) | 1.1 / 0.8 | 99.4% / 99.4% | 89.5% / 88.9% | 60.7% / 60.9% | 80.5 / 80.5 | 0 | no / no |
| mixed 32/16 (re-ranker 16-bit; added after the first run) | 1.4 / 1.4 | 100% / 100% | 99.0% / 98.8% | 91.8% / 91.8% | 80.5 / 80.5 | 2,571 / 2,570 | yes / no (98.8% against the 99% line) |
| bfloat16 (PyTorch only) | 1.4 | 95.3% | 43.4% | 2.0% | 79.9 | 0 | no |

**By part**, to see where the precision is lost (JAX; PyTorch agrees
within a point):

| Rule | float16: top-1 / top-10 set / top-50 set same | Largest error within the true top 50 |
| --- | --- | --- |
| `student_logits` | 98.8% / 83.4% / 49.0% | 0.68 |
| `rerank_default` on exact scores | 100% / 99.0% / 91.8% | 0.021 |
| `rerank_default_lowered` on exact scores | 100% / 99.0% / 91.8% | 0.021 |
| `hop_score` on exact scores | 100% / 98.4% / 93.9% | 3.2e-4 |
| `rerank_combined` on exact scores | 99.8% / 97.7% / 84.8% | 0.027 |

- **32-bit changes no ranking**, anywhere, in either backend.
- **No NaN and no overflow in any run.** Half precision fails quietly,
  by reordering, not by blowing up.
- **The prediction in the plan was wrong.** It expected the solve to
  be the weak part. The solve in 16-bit keeps the top-1 for every item
  and the top-10 set for 99%. The *student* is the weak part: its
  logits are off by up to 1.2, and the top-10 set changes for one item
  in six. The student's score is `w_embed · log((1 + cos) / 2)` with
  `w_embed` about 40 on this checkpoint, so a cosine error of about
  0.01 from a 384-term 16-bit dot product becomes about 0.5 in the
  logit, and near-tied folders swap.
- **So the mixed form as requested (student in 16-bit) does not
  hold**, and the useful one is the reverse: student in 32-bit,
  re-ranker in 16-bit. That is also where the memory is: the
  re-ranker's arrays are items × folders, the student's tables are
  not.
- **Minus infinities:** about 2,570 of 3.16 million logits (0.08%), all
  far down the list: scores below about 6e-8 are zero in 16-bit. They
  are harmless for the top of the list and would matter for a loss
  that takes the log of every folder's score.
- **hit@10 is unchanged in every 16-bit form** (80.5), and moves by
  0.2 on the student alone. On the measure that the tests report,
  half precision costs nothing here; on exact agreement of the top-10
  set it costs 1% for the re-ranker and 10 to 17% once the student is
  included.
- **bfloat16 is much worse** than fp16 (it has fewer mantissa bits),
  and the card would emulate it anyway.

**Reading.** 32-bit is safe. The re-ranker can run in fp16 with the
student kept in 32-bit, at the edge of the 99% line set in advance (it
passes in JAX and misses by 0.2 points in PyTorch), with no change in
hit@10. The student should not run in fp16 as written. These are CPU
runs; a GPU's fp16 arithmetic can differ in the last bit and the
memory saving is only measurable there.

**For the PC**, at commit `7303437` or later:

```bash
# random problem (no data files): numbers, time and peak memory on the card
python prototypes/embedding_student_sweep/prolog/check_precision.py \
    --nodes 6174 --items 512 --torch-device cuda --out precision_gpu.json

# the trained student, if a checkpoint is on the PC
python prototypes/embedding_student_sweep/prolog/check_precision.py \
    --data /tmp/fixture.npz --ckpt <checkpoint.npz> --items 512 \
    --torch-device cuda --out precision_gpu_real.json
```

The table's memory column (`peak_gpu_mb` in the JSON) is filled only
on `cuda`. `check_arrays.py` and `check_sweeps.py` were not changed by
this, so runs of them already under way on the PC are still testing
the current code.

## The 16-bit check, reshaped: plan addition, written before the code

Added after the first 16-bit results, on John's and dot's guidance,
and committed before the code below.

**The measure that matters.** More folders or more items on the 6 GB
card with no lost shortlist hits, not whether every operation can run
in half precision. So two things are reported that the first run did
not have:

- *Lost hits:* items whose true folder was in the top 10 (and top 50)
  in 64-bit and is not at this precision, and items gained. This
  replaces "top-10 set unchanged" as the test of usability.
- *Peak memory, measured,* per variant, at 100,000 and 1,000,000
  folders. Nothing is assumed to double.

**Storage and accumulation as separate variables.**

| Variant | Stored as | Computed in |
| --- | --- | --- |
| float32 | 32-bit | 32-bit |
| float16 | 16-bit | 16-bit |
| fp16 storage, fp32 compute | 16-bit (inputs are rounded to 16-bit and held that way) | 32-bit: the solve, both normalizations and the final ranking |
| mixed 16/32, mixed 32/16 | as in the first run | |

The third is the first mixed form dot asks for: it tests what rounding
the stored arrays costs, with all sums in 32-bit. In it the spec's
`tiny` and `masked` constants, which underflow and overflow in 16-bit
(noted by the PC session), are only ever used in 32-bit.

**Scaling run** (`--scale`), PyTorch on the card: for each variant,
the default re-ranker with the hand-written solve and with the lowered
one, over a grid of folder counts and batch sizes, stopping each
series at the first failure. Reported: the largest batch at each
folder count, the largest folder count at a fixed batch, the peak
memory, and that peak divided by the size of one items × folders
array at the variant's storage width, which says how many such arrays
are alive at the peak and so which intermediates dominate. For this
run the axes and levels are built in Python from a random tree,
because exporting a million folders through SWI-Prolog is slow; that
is a second place where order is built, used for this memory test
only.

**Kept apart in the write-up.** Parity on the random-tree fixture is
established (CPU, and by the PC on the card). Still open and separate:
the same on a trained WordNet checkpoint on the card, and training in
32-bit.

### The 16-bit check, reshaped: results on the CPU

`prolog/check_precision.py` with the additions above; the same
trained student, 512 real test items, 6,174 folders. Numbers in
`results_prolog_precision_cpu.json`. This replaces the "usable" column
of the first 16-bit results; those tables' other numbers stand.

**Lost shortlist hits against 64-bit**, JAX / PyTorch. 412 of the 512
items have their true folder in the 64-bit top 10.

| Rule | Variant | Hits lost at 10 | Hits lost at 50 | Top-10 set same | hit@10 |
| --- | --- | --- | --- | --- | --- |
| `filed` (student, softmax, re-ranker) | float32 | 0 / 0 | 0 / 0 | 100% / 100% | 80.5 |
| `filed` | fp16 storage, fp32 compute | 0 / 0 | 0 / 0 | 100% / 100% | 80.5 |
| `filed` | mixed 32/16 (re-ranker in 16-bit) | 0 / 0 | 0 / 0 | 99.0% / 98.8% | 80.5 |
| `filed` | mixed 16/32 (student in 16-bit) | 0 / 0 | 0 / 0 | 89.5% / 88.9% | 80.5 |
| `filed` | float16 throughout | 0 / 0 | 0 / 0 | 89.6% / 89.8% | 80.5 |
| `filed` | bfloat16 (PyTorch) | 7 | 0 | 43.4% | 79.9 |
| `student_logits` alone | fp16 storage, fp32 compute | 0 / 0 | 0 / 0 | 98.4% / 98.4% | 80.3 |
| `student_logits` alone | float16 | 2 / 1 | 1 / 1 | 83.4% / 84.4% | 80.1 |
| `rerank_combined` on exact scores | fp16 storage, fp32 compute | 0 / 0 | 0 / 0 | 99.6% / 99.6% | 80.7 |
| `rerank_combined` on exact scores | float16 | 0 / 0 | 0 / 0 | 97.7% / 96.9% | 80.7 |

- **By the measure that matters, every fp16 form of the joined
  pipeline loses no hit**, at 10 or at 50, in either backend. Narrowing
  the final logits to 16-bit for storage afterwards loses none either.
  The top-10 *sets* do change (for one item in ten when the student is
  in 16-bit), but the folders that swap are not the true one.
- **Storage in 16-bit with every sum in 32-bit is the cleanest
  form**: no hit lost, top-10 sets unchanged for the joined rule, no
  minus infinities. Rounding what is stored costs almost nothing;
  accumulating in 16-bit is what moves rankings.
- **The student alone in 16-bit is the one form that loses hits** (1
  or 2 of 412 at 10), and the re-ranker then puts them back in this
  sample. That is not something to rely on.
- **bfloat16 loses hits** and stays ruled out.
- **Sample size.** No hit lost in 512 items bounds the loss rate below
  about 0.6% at 95% confidence, not at zero. A full test split (2,129
  items) and more than one seed would tighten it.

**What this does and does not say about memory.** Nothing yet: memory
was not measured here, and dot's caution applies. In "fp16 storage,
fp32 compute" the stored arrays halve, but the solve's working arrays
are 32-bit and are items × folders too, so the peak may not halve.
The scaling run below measures it, and reports how many stored-width
arrays are alive at the peak.

**Kept apart.** Parity of the lowered code on the random-tree fixture
is established on the CPU and, by the PC, on the card. Not yet done on
the card: these precision checks on the trained WordNet checkpoint,
and training in 32-bit (the update loop has been compared in 64-bit
only).

**For the PC**, at the commit that adds this section or later:

```bash
# 1. accuracy by precision, random problem, with time and peak memory per case
python prototypes/embedding_student_sweep/prolog/check_precision.py \
    --nodes 6174 --items 512 --torch-device cuda --out precision_gpu.json

# 2. the same on the trained student, if the fixture and a checkpoint are on the PC
python prototypes/embedding_student_sweep/prolog/check_precision.py \
    --data /tmp/fixture.npz --ckpt <checkpoint.npz> --items 512 \
    --torch-device cuda --out precision_gpu_real.json

# 3. memory at scale, per variant: largest batch at 100k and 1M folders,
#    and the largest folder count at each batch (2M and 4M are in the default grid)
python prototypes/embedding_student_sweep/prolog/check_precision.py \
    --scale --torch-device cuda --out precision_scale_gpu.json
```

Run 3 prints, for float32, float16 and "fp16 storage, fp32 compute",
and for the hand-written and the lowered solve: the largest batch that
fit at each folder count, the peak memory there, and that peak in
units of one stored items × folders array. Reading across batch sizes
at a fixed folder count gives the largest batch; reading down folder
counts at a fixed batch gives the largest tree. Building the 2M and 4M
trees takes a minute or two each in Python before the timing starts;
`--scale-nodes 100000 1000000` skips them.

### The 16-bit check by hit@k: results on the CPU

John's measure: what matters is the share of items whose true folder
lands within the top k, not agreement with the 64-bit output.
`check_precision.py` now prints that curve first, with the 64-bit row
beside each variant and the difference in brackets, and the list size
for 90% reliable recall. Lost hits are a secondary column; agreement
of the top-k sets, logit errors and dtypes are in the JSON only. Same
trained student, 512 real test items, 6,174 folders; one item is 0.2
points. PyTorch shown; JAX is within one item everywhere.

**The full pipeline** (`filed`: student, softmax, default re-ranker):

| Precision | hit@1 | hit@5 | hit@10 | hit@20 | hit@50 | hit@120 | List for 90% reliable | Hits lost at 10 / 50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| float64 | 35.7 | 70.5 | 80.5 | 86.3 | 92.0 | 95.7 | 65 | |
| float32 | 35.7 | 70.5 | 80.5 | 86.3 | 92.0 | 95.7 | 65 | 0 / 0 |
| fp16 storage, fp32 compute | 35.7 | 70.5 | 80.5 | 86.3 | 92.0 | 95.7 | 65 | 0 / 0 |
| student 32-bit, re-ranker 16-bit | 35.7 | 70.5 | 80.5 | 86.3 | 92.0 | 95.7 | 64 | 0 / 0 |
| student 16-bit, re-ranker 32-bit | 35.5 (-0.2) | 70.5 | 80.5 | 86.1 (-0.2) | 92.0 | 95.5 (-0.2) | 62 | 0 / 0 |
| float16 throughout | 35.5 (-0.2) | 70.5 | 80.5 | 86.1 (-0.2) | 92.0 | 95.5 (-0.2) | 62 | 0 / 0 |
| bfloat16 | 33.8 (-2.0) | 70.7 (+0.2) | 79.9 (-0.6) | 86.7 (+0.4) | 92.2 (+0.2) | 95.5 (-0.2) | 53 | 7 / 0 |

**The student alone** (`student_logits`):

| Precision | hit@1 | hit@5 | hit@10 | hit@20 | hit@50 | hit@120 | List for 90% reliable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| float64 | 38.3 | 71.7 | 80.3 | 85.7 | 90.8 | 93.8 | 73 |
| float32 | 38.3 | 71.7 | 80.3 | 85.7 | 90.8 | 93.8 | 73 |
| fp16 storage, fp32 compute | 38.3 | 71.7 | 80.3 | 85.7 | 90.8 | 93.8 | 73 |
| float16 | 38.7 (+0.4) | 71.5 (-0.2) | 80.1 (-0.2) | 85.9 (+0.2) | 90.6 (-0.2) | 93.8 | 76 |
| bfloat16 | 40.4 (+2.1) | 71.9 (+0.2) | 79.5 (-0.8) | 85.9 (+0.2) | 90.4 (-0.4) | 93.6 (-0.2) | 91 |

**The combined softmax on exact scores** (`rerank_combined`):

| Precision | hit@1 | hit@5 | hit@10 | hit@20 | hit@50 | hit@120 | List for 90% reliable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| float64 | 38.5 | 71.9 | 80.7 | 87.1 | 91.4 | 94.9 | 54 |
| float32, and fp16 storage with fp32 compute | 38.5 | 71.9 | 80.7 | 87.1 | 91.4 | 94.9 | 54 |
| float16 | 38.3 (-0.2) | 71.9 | 80.7 | 86.9 (-0.2) | 91.6 (+0.2) | 94.9 | 55 |
| bfloat16 | 38.3 (-0.2) | 71.7 (-0.2) | 80.5 (-0.2) | 86.5 (-0.6) | 91.6 (+0.2) | 94.9 | 56 |

- **32-bit, and 16-bit storage with 32-bit sums, give the 64-bit
  curve exactly**, at every k, for every rule.
- **Half precision in the re-ranker alone moves nothing** in the
  pipeline's curve; the reliable list goes from 65 to 64.
- **Half precision throughout moves the curve by at most one item at
  any k** (0.2 points of 512), in both directions, for the pipeline
  and for each part. No NaN anywhere.
- **bfloat16 moves hit@1 by two points** and hit@10 by 0.6 to 0.8. It
  is the only variant with a visible cost.
- **The reliable-list size is noisier than the curve.** It is the
  first k whose lower bound clears 90%, so one item crossing a
  threshold moves it by several folders (65 → 62 for the pipeline in
  16-bit, with hit@50 unchanged; 73 → 76 for the student alone).
  Read it with the hit@k columns, not by itself.
- **One item is 0.2 points here**, so differences of 0.2 are a single
  item changing and cannot be told from none. The full test split
  (2,129 items, five seeds) would resolve 0.05.

**Reading.** On the measure that matters, fp16 costs nothing that 512
items can detect, for the re-ranker, the student or both. The choice
between the fp16 forms can then be made on memory, which is what the
card has to measure. bfloat16 is out.

The commands for the PC are unchanged (the three in the section
above); at the commit that adds this section or later they print the
curve first.

## Training in reduced precision: plan, written before the code

This section was committed before the code and before any result.

**Why.** Everything so far trained in 64-bit and only scored in lower
precision. Training is where memory matters most (activations are kept
for the backward pass), and where half precision is riskiest (small
gradients round to zero).

**What is trained.** The KL + margin student with the key penalty, by
the lowered `training_loss` and the backend's own Adam, exactly as the
sweeps: keys and values start from the same spherical k-means
centroids, `w_embed` 1, `mix` 0; batches of 256 training items in the
same order; per-parameter learning rates and the projection from the
spec. Fresh split, seed 1.

| Variant | Master weights and optimizer | Student (matrix products, top-k, gather, activations) | Loss, softmaxes, key penalty |
| --- | --- | --- | --- |
| float64 | 64-bit | 64-bit | 64-bit |
| float32 | 32-bit | 32-bit | 32-bit |
| mixed fp16 | 32-bit | 16-bit: weights and inputs are narrowed for the forward pass, the logits widened afterwards | 32-bit |

The mixed form uses dynamic loss scaling: the loss is multiplied by a
scale before the backward pass and the gradients divided by it; a step
whose gradients are not finite is skipped and the scale halved; after
200 good steps in a row the scale doubles. Start 1,024.

To split the loss at the logits, one rule is added to the spec,
`training_loss_from_logits(Z, Q, Hops, Target, Loss)`, and
`training_loss` is rewritten to call it, so the mixed form composes two
lowered rules and writes no loss by hand.

**Reported, per variant and backend.**

- After training: the hit@k curve on test items (1, 5, 10, 20, 50,
  120) and the list size for 90% reliable recall, scored in 64-bit
  from the trained weights so that only training differs; with the
  64-bit row beside it.
- The loss every 10 steps; steps skipped by loss scaling and the
  scale's path; any non-finite loss.
- The dtypes actually used: of the master weights, the student's
  logits and the loss.
- On a GPU: peak memory per step, time per step, and with
  `--largest-batch` the largest batch that trains two steps.

**Here, on the CPU:** a short run to check the code, 130 steps (about two
epochs: the 17,026 training items at batch 256 give 66 steps per epoch). It is not a trained model; the full run
(100 epochs in the sweeps) belongs on the card.

**What would count as fine, fixed in advance:** no non-finite loss, at
most 1% of steps skipped, and after training every hit@k within the
spread that the float32 run shows against float64 plus one item. If
float32 itself drifts from float64 by more than a point at hit@10,
that is reported as the finding and the mixed form is judged against
float32.

### Training in reduced precision: results on the CPU

`prolog/check_training_precision.py`; 10 epochs (660 steps of 256),
6,174 folders, 512 test items, CPU. Numbers in
`results_prolog_training_precision_cpu.json`. This is a short run to
check the code, about a tenth of the sweeps' training; one item is 0.2
points.

**A bug found on the way.** The spec's stand-in for minus infinity in
the margin loss, -1e300, does not fit below 64-bit. PyTorch refused
it; in JAX the same value would overflow to a real infinity (not tested
separately; the fix applies to both).
The runtime now keeps the mask value finite in the array's own
precision. So before this fix the lowered margin loss could not be
trained in 32-bit in PyTorch at all. `check_arrays.py` still passes
with the change.

**After training**, scored in 64-bit from the trained weights; in
brackets the difference from the 64-bit run of the same backend:

| Backend | Trained in | hit@1 | hit@5 | hit@10 | hit@20 | hit@50 | hit@120 | List for 90% reliable | Final loss | Steps skipped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | before training | 36.3 | 60.9 | 69.1 | 75.2 | 83.0 | 88.7 | 233 | 4.130 | |
| JAX | float64 | 45.3 | 72.5 | 79.3 | 85.2 | 89.1 | 93.4 | 89 | 2.304 | 0 |
| JAX | float32 | 44.1 (-1.2) | 72.3 (-0.2) | 80.1 (+0.8) | 85.4 (+0.2) | 89.6 (+0.6) | 93.4 | 86 | 2.309 | 0 |
| JAX | mixed fp16 | 43.9 (-1.4) | 73.0 (+0.6) | 80.1 (+0.8) | 85.4 (+0.2) | 89.1 | 93.4 | 90 | 2.323 | 0 |
| PyTorch | float64 | 45.3 | 72.5 | 79.3 | 85.2 | 89.1 | 93.4 | 89 | 2.304 | 0 |
| PyTorch | float32 | 43.9 (-1.4) | 72.5 | 79.9 (+0.6) | 85.2 | 89.1 | 93.4 | 87 | 2.301 | 0 |
| PyTorch | mixed fp16 | 43.9 (-1.4) | 72.5 | 80.3 (+1.0) | 85.0 (-0.2) | 89.5 (+0.4) | 93.2 (-0.2) | 91 | 2.298 | 0 |
| PyTorch | float64, another seed (init and batch order) | 44.9 (-0.4) | 74.2 (+1.7) | 80.7 (+1.4) | 84.8 (-0.4) | 90.2 (+1.1) | 93.4 | 101 | 2.120 | 0 |

Dtypes actually used, read from the tensors: float64 / float64 /
float64, float32 / float32 / float32, and for the mixed form float32
master weights, float16 student logits, float32 loss.

- **Training works in all three**: no non-finite loss, no step
  skipped. The mixed form's loss scale grew from 1,024 to 8,192 over
  the run and never had to back off.
- **JAX and PyTorch give the same 64-bit result** to every digit shown.
- **32-bit training does not retrace 64-bit training.** After 660
  steps the curves differ by up to 1.4 points (seven items at hit@1),
  in both directions. That is not a loss of quality: the final losses
  agree to 0.005, and the differences have both signs. Training
  amplifies rounding; two runs that differ in the last bit end at
  different, equally good, weights.
- **Mixed fp16 is inside that same spread**: at most 1.4 points from
  64-bit, against 1.2 to 1.4 for 32-bit. By the rule fixed in advance
  it is fine.
- **A second seed moves the 64-bit curve by as much** (up to 1.7
  points, reliable list 89 against 101). So the precision differences
  here are no larger than the difference between two ordinary runs,
  and cannot be told from it with one seed. Deciding whether mixed
  fp16 costs anything after full training needs several seeds per
  variant, on the card.

**Not shown by this run.** Memory (not measurable on the CPU), a full
100-epoch training, and all-16-bit weights, which were not tried
because the optimizer's small updates would be lost in 16-bit master
weights.

**For the PC**, at the commit that adds this section or later, from the
repository root. All three need the fixture; none needs a checkpoint.

```bash
# 1. short run, to confirm the card agrees with the CPU table above (a few minutes)
python prototypes/embedding_student_sweep/prolog/check_training_precision.py \
    --data /tmp/fixture.npz --epochs 10 --backends torch --torch-device cuda \
    --out training_gpu_short.json

# 2. full training as in the sweeps, three seeds, each variant
for seed in 1 2 3; do
  python prototypes/embedding_student_sweep/prolog/check_training_precision.py \
      --data /tmp/fixture.npz --epochs 100 --seed $seed --backends torch --torch-device cuda \
      --out training_gpu_full_s$seed.json
done

# 3. the largest batch that trains, per variant, with peak memory per step
python prototypes/embedding_student_sweep/prolog/check_training_precision.py \
    --data /tmp/fixture.npz --largest-batch --backends torch --torch-device cuda \
    --out training_gpu_batch.json
```

Runs 1 and 2 print the hit@k table above and record the peak memory
per step (`peak_gpu_mb`) and the time per step in the JSON. Run 3
tries batches of 256 up to 16,384 and stops each variant at the first
that fails. Add `jax` to `--backends` where JAX has the GPU. What to
read: whether the three seeds' spread within a variant covers the
differences between variants, and whether the mixed form's peak memory
is in fact lower, since its loss and softmaxes stay in 32-bit and are
items × folders too.

## Where the training memory goes: plan, written before the code

Committed before the code and before any result.

**The question (John's).** Mixed precision looks fine; what matters is
where most of the memory is used, per precision.

**Method.** Two parts, in `prolog/measure_training_memory.py`.

1. *Accounting, exact and the same on any device.* The module lowered
   from the spec is instrumented so that every array a rule produces
   during one training step is recorded with its rule, shape and
   dtype. These are the arrays a backward pass keeps. They are grouped
   into: parameters and optimizer state; inputs (the batch, the title
   table, the hop targets); the student's activations; the loss's
   arrays; and, for a step that also runs the re-ranker, its arrays.
   Each group is given in megabytes and the large ones in units of one
   items × folders array, by dtype.
2. *Measurement, on the card only.* Peak memory with the parameters
   and inputs loaded; after a forward pass with no gradient; after a
   forward pass with gradient; and after the backward pass. The
   differences are the transient working memory, what is kept for the
   backward pass, and the gradient's own workspace. The accounted
   total is printed beside the measured one, so what the accounting
   misses is visible.

**Two things stated in advance.**

- The training step of the sweeps trains the *student only*. The
  re-ranker is not in it, so its items × folders arrays and the
  solve's workspace are not part of training memory today. They are
  shown separately, for `filed_loss`, which would be the step if the
  two were trained together.
- The accounting counts each named result once. Temporaries inside a
  single elementwise expression and the solve kernel's internal arrays
  are not named, so they appear only in the measured numbers.

## Where the training memory goes: results (accounting, CPU)

`prolog/measure_training_memory.py`, real tree (6,174 folders), batch
256, 64 heads, dimension 384. Numbers in
`results_prolog_training_memory_cpu.json`. This is the accounting part
only; the on-card peaks have not been run (command below). One
items × folders array is 3.0 MB in float16, 6.0 MB in float32 and
12.1 MB in float64.

**The training step of the sweeps (student only), megabytes:**

| Component | float64 | float32 | mixed fp16 |
| --- | --- | --- | --- |
| Loss arrays, items × folders (5 in the KL term, 1 in the margin term) | 72.4 | 36.2 | 36.2 (float32) |
| Student activations, items × folders (cosine to every title, the logits) | 24.1 | 12.1 | 6.0 (float16) |
| Wide copy of the logits handed to the loss | none | none | 6.0 (float32) |
| Hop targets (input, items × folders) | 12.1 | 6.0 | 6.0 (float32) |
| Title table (folders × dim) | 18.1 | 9.0 | 4.5 (float16) |
| Student activations, items × k × dim | 18.0 | 9.0 | 6.7 |
| Key-penalty arrays, items × k × dim or k | 9.8 | 4.9 | 4.9 |
| Parameters, gradients and Adam's two moments | 1.5 | 0.8 | 0.8 |
| Everything else | 3.8 | 1.9 | 1.4 |
| **Accounted total** | **159.8** | **79.9** | **72.5** |

- **Most of the memory is items × folders arrays, and most of those
  belong to the loss, not the student.** In mixed fp16 they are 54 of
  73 MB (75%): eight in float32 and two in float16. The KL term alone
  names five (30 MB, 42% of the total).
- **Mixed fp16 saves 9% over float32 here, not half.** It halves the
  student's two arrays and the title table, but adds a float32 copy of
  the logits, and the loss stays in float32.
- **Parameters and optimizer state are 1%.** The student has 64 heads;
  the title table is frozen and has no gradient or moments.

**If the re-ranker were trained with the student (`filed_loss`):** the
re-ranker names four items × folders arrays in float32 (the softmax of
the logits, the solve's result, the score, its log) and the margin
loss one. The mixed total is 51 MB, less than the student-only step,
because that step has no KL term. The solve kernel's internal arrays
are not in this figure (stated in the plan); only the on-card
measurement shows them.

**What would cut it, not tried:** of the KL term's five arrays, two
depend only on the hop targets, so the teacher's log-probabilities
could be stored once per item instead of rebuilt each step, and two
are the logits and targets divided by the temperature, which could be
folded into the next step. The hop targets are small whole numbers and
do not need float32.

**Limits.** One batch size and one tree. The accounting counts named
results; temporaries inside one expression, the solve's internals and
the backward pass's own workspace are missing, so the real peak is
higher by an amount not yet measured. Whether PyTorch frees a named
array before the backward pass is also not visible here.

On the PC:

```
python prolog/measure_training_memory.py --data fixture.npz --torch-device cuda --out results_prolog_training_memory_gpu.json
```

## Conjugate gradients on a batch with zero rows: fault and fix

Found by dot in review. The loop works on a batch, one right-hand side
per row, and rows finish at different steps. A row whose right-hand
side is all zeros is finished before the first step, and its P · AP
and R · Z are 0, so the step divided 0 by 0.

**Reproduced on this code before the fix** (`prolog/check_cg_zero_rows.py`,
300 folders with extra edges, a batch of five: an ordinary row, a
one-hot row, a row scaled by 1e-30, and two zero rows):

| Route | JAX | PyTorch |
| --- | --- | --- |
| Loop written in the spec (`solve_leaky_iterated`, `solve_leaky_declared`) | stopped after the first step; the other rows 96% wrong, zero rows NaN | ran all 5,000 steps; NaN |
| Generic goal (`solve_cg`) | correct (the library's solver) | NaN |
| Graph kernel | correct (the library's solver) | NaN |

So the fault was in three places, not one: the loop in the spec, and
the two hand-written PyTorch loops (`cg_torch`, `solve_cg_torch`). The
JAX routes that call `jax.scipy.sparse.linalg.cg` were never affected.
All gradients through the faulty routes were NaN.

**The fix.**

- One new elementwise operation, `positive(X)`: 1 where X > 0, else 0
  (also for NaN). It is a mask and carries no gradient.
- `cg_step` takes the right-hand side and the tolerance, and works out
  per item whether it is still live: residual above the tolerance, and
  P · AP and R · Z positive. Each denominator is replaced by 1 where
  the item is not live *before* the division, and a finished item's
  whole state (estimate, residual, direction, R · Z) is carried over
  unchanged. The per-item test is a rule of its own, `cg_excess`,
  shared with the stopping rule.
- The two PyTorch loops got the same change with `torch.where`.
- `iterate` in PyTorch now tests "not > 0", as JAX does, so a NaN from
  a stopping rule ends the loop on both backends instead of one.

**After the fix:** all nine forward cases pass (SWI reference, and four
routes on each backend): no NaN, zero rows exactly zero, worst error on
the other rows 7e-13 against a dense solve. The PyTorch spec loop takes
88 steps instead of 5,000. Gradients with respect to the conductances
and the leak, with a loss that also gives the adjoint solve a zero
row, agree with a dense solve's gradient to 2e-12 (implicit routes)
and 2e-11 (PyTorch through the loop). Results in
`results_prolog_cg_zero_rows.json`. `check_arrays.py` still passes.

**One side effect.** A row used to keep iterating until the slowest
row finished, and so ended more accurate than asked. Now it stops at
its tolerance. In `check_arrays.py` the graph solves' distance from
the reference went from 2.4e-10 to 6.7e-10 (limit 1e-8), and the
gradients through the different routes agree to nine digits instead
of ten.

**Not done.** JAX cannot take a reverse-mode gradient through
`solve_leaky_iterated` directly (a `while_loop`); that was so before
and is why `solve_leaky_declared` exists. A row that breaks down
(P · AP not positive while the residual is still large) is frozen
with its residual above the tolerance, and nothing reports it. Not run
on a GPU:

```
python prolog/check_cg_zero_rows.py --torch-device cuda --out results_prolog_cg_zero_rows_gpu.json
```

## The generators' Python text moved to template files

Asked for as a follow-up: move the code that writes Python with
`format/2` onto the project's two template systems where that is an
improvement. Both generators here did that: `array_gen.pl` and the
earlier `reranker_gen.pl`.

**Conventions followed.** As in `src/unifyweaver/targets/wam_cpp_templates.pl`:
a template has an id, the id maps to one file under a root found from
the loading module's own location, a `.stache` file is loaded (and so
checked) with `load_stache_file/2`, and nothing can redirect the
loading. The loader is `prolog/gen_templates.pl`. The files are in
`prolog/templates/`, inside the prototype, not under the repository's
`templates/targets/`, because the prototype changes nothing outside
its own folder. Nothing under `src/` was changed.

**What moved, and to which system.**

| Piece | File | System |
| --- | --- | --- |
| Module of `array_gen.pl`: header, `SPEC_HASH`, `SETTINGS`, `PARAMS`, `OPTIMIZER`, `LEARNING_RATE`, `TRAIN`, `SHAPES` | `array_module.py.mustache` | `template_system.pl`; `OPTIMIZER` and `TRAIN` are sections (`None` when absent) |
| A settings or shape line, a parameter line, the function shell (`def`, body, `return`) | `array_parts.py.mustache` | `template_system.pl`, as a library: `{{match part}}` with literal cases |
| One body goal to one statement, 18 cases | `array_read`, `array_index`, `array_call`, `array_control` `.py.stache` | `pattern_stache`: each case is the goal's shape |
| Module of `reranker_gen.pl`, including the fixed function definitions | `reranker_module.py.mustache` | `template_system.pl`; the import line is a literal `{{match backend}}` |
| A settings line, a parameter line, one function per declared leak and readout | `reranker_parts.py.mustache` | `template_system.pl`, as a library |

The statement files are where the change shows most. A case reads as
the goal with Python names in place of its variables, for example

```
{{case gather(A, index(Name), Out)}}    {{Out}} = K.gather({{A}}, "{{Name}}")
```

The Prolog side no longer contains Python statements. It checks each
goal, names its results, and hands the template a ground goal
(`resolve/5`); the template alone says what text that goal becomes.

**What stayed inline, and why.**

- Elementwise expressions (`(a + b)`, `K.col(x)`, `K.maximum(a, b)`):
  short, nested, built recursively from the term. A template per
  operator would hide a one-line rule.
- A quoted index name, one sweep datum (`("node", v3)`), a quoted axis
  list, comma-joined argument lists: fragments of a few characters.
- The same for `reranker_gen.pl`: expressions, and the one-line values
  of `COMBINE`, `STANDARDIZE` and `OBJECTIVE`.
- Error messages and the shape checker: not output text.
- `array_steps.pl` (the SWI reference) and the check scripts write
  numbers and data files, not code; unchanged.

**The output text did not change.** `array_gen.pl` on `model_spec.pl`,
and `reranker_gen.pl` on five spec variants for both backends (11
files), are byte-identical before and after.

**One thing found about `pattern_stache`.** Its rendering time grows
steeply with the number of cases in a file: measured 0.06 ms a render
with 2 cases, 0.24 with 5, 1.1 with 10, 8.1 with 20. One file with all
18 statement cases made a generation take 2.5 s (0.06 s before the
move). Split into four files of four to six cases it takes 0.19 s.
The engine re-reads the template text on every render. That is in
`src/` and was not changed here.

**Failing closed.** Both systems leave an unknown placeholder in the
output as it stands, and a `.stache` file with no matching case
renders nothing. `gen_templates.pl` refuses both: any `{{` left in
rendered text, an empty statement, or an unknown library part raises
an error.

**Checks after the move:** `check_arrays.py` (with the trained
checkpoint), `check_cg_zero_rows.py`, `check_sweeps.py` (random and
real tree) and `check_parity.py` (random and real tree) all pass.

## Two lowering routes: direct, and Circuit IR as a fallback

Until now the prototype went straight from the Prolog spec to JAX and
PyTorch. Circuit IR (`src/unifyweaver/targets/wam_circuit_*`, status in
`docs/WAM_CIRCUIT_STATUS.md`) was not involved. `prolog/array_routes.pl`
adds it as a second route, chosen per predicate.

**The setting.** `--route=direct | fallback | circuit` on
`array_routes.pl`, or a fact `lowering_route(R)` in the spec; the
command line wins, and without either the route is `direct`.

| Setting | What it does |
| --- | --- |
| `direct` (default) | Exactly `array_gen.pl`: same output, byte for byte, and the same refusals. |
| `fallback` | A rule the direct lowering accepts is lowered directly. A predicate it refuses goes through Circuit IR if Circuit IR accepts it. |
| `circuit` | Nothing is lowered directly. |

`--report=FILE` writes what each route can do with each predicate, why
not where it cannot, and the route taken. A predicate that no permitted
route can lower is an error unless `--allow-unrouted` is given. Under
`fallback` and `circuit` the module also carries `ROUTE_SETTING` and
`ROUTES`, and one function per predicate lowered through Circuit IR.

**What a Circuit IR function is.** Circuit IR compiles the predicate to
WAM code and to the circuit that executes one WAM step. The generated
function `name(K)` calls `K.circuit("name")`, which steps that circuit
with the Circuit IR evaluator of the backend and reads the answer back
from the final heap (`read_circuit_answer` in `array_runtime.py`). The
circuits are written to a side file (`--circuits=FILE`, about 2 MB a
predicate) and given to `Context(circuits=...)`.

**The route table for the model spec** (`model_spec.pl`):

| | Count | Direct | Circuit IR |
| --- | --- | --- | --- |
| Rules (the model: student, losses, re-rankers, solves) | 52 | all 52 | none: every one has array goals, which are built-ins to Circuit IR |
| Declarations read as data (`setting`, `param`, `axis`, ...) | 10 | not code | 3 could be expressed (`optimizer`, `train`, `tree`: one clause each); 7 have several clauses |

So for the model as it stands the fallback never fires: everything
that is code goes direct, and nothing is reachable only through
Circuit IR. Under `circuit` alone none of the 52 rules can be lowered.

**A spec that needs both** (`prolog/route_demo_spec.pl`, written for
this check):

| Predicate | Direct | Circuit IR | Route under `fallback` |
| --- | --- | --- | --- |
| `scaled`, `shifted` (array rules) | yes | no: array goals | direct |
| `default_leak`, `default_readout`, `wrap` (single facts, one with a compound and a shared variable) | no: not a rule of array goals | yes | circuit |
| `reranker_choice` (a rule calling two of those) | no: its goals are not array goals | yes | circuit |
| `color` (two clauses) | no | no: choice points (milestone M2d) | none |
| `double` (`Y is X * 2`) | no | no: arithmetic (milestone M3) | none |
| `mixed` (a symbolic goal and an array goal in one rule) | no | no | none |
| `uses_mixed` (an array rule that calls `mixed`) | no: its callee is not lowered | no | none |

**No predicate can go both ways today.** The direct route takes only
rules made of array goals; Circuit IR takes only predicates with none.
So there is no predicate on which the two routes' results can be
compared with each other. Each route is compared with its own
references instead.

**Checks** (`prolog/check_routes.py`, results in
`results_prolog_routes.json`):

- **Setting `direct`:** on the model spec the output is byte-identical
  to `array_gen.pl`'s; on the demo spec it refuses, as `array_gen.pl`
  does.
- **Setting `fallback`:** on the model spec the 52 directly lowered
  functions are the same text as before, with the route table added
  after them. On the demo spec it refuses without `--allow-unrouted`
  and names the four predicates with no route.
- **Circuit route, four predicates:** ordinary Prolog resolution, the
  Prolog circuit evaluator, the NumPy circuit evaluator and the
  generated function on JAX give the same answer for each, including
  the shared unbound variable in `wrap` (`[A,pair(A,[A])]`).
- **Direct route, demo spec:** `scaled` and `shifted` on JAX and on
  PyTorch equal NumPy to 1e-12.
- **PyTorch through Circuit IR:** not run; the four predicates report
  that they are waiting for the backend.
- 15 checks pass, 0 fail, 4 are waiting. The earlier checks
  still pass: `check_arrays.py` (with the trained checkpoint),
  `check_cg_zero_rows.py`, and `check_sweeps.py` and `check_parity.py`
  on the random tree (their real-tree runs were not repeated for this
  change).

**Two predicates under one Python name are refused** (found by dot in
review of the source, then reproduced). The plan tells predicates
apart by name and arity; the emitter used the bare name. With a fact
`scaled(symbolic)` beside the demo's `scaled/2`, `fallback` wrote
`def scaled(K, a0)` and later `def scaled(K)`; Python keeps the last,
so `shifted` called the wrong one, and `ROUTES` had the key twice.
`array_routes.pl` now stops before writing anything and names both
predicates. `check_routes.py` covers the case under all three
settings (18 checks pass, 4 waiting on the PyTorch backend).

**What stays out of reach.**

- *Through Circuit IR today:* any predicate with more than one clause,
  any arithmetic or built-in, and therefore every array rule. Those are
  Circuit IR's open milestones (M2d, M3), not something the fallback
  can supply.
- *A rule that mixes symbolic and array goals* can go neither way. A
  direct rule cannot call a predicate lowered through Circuit IR yet:
  the answer is a term, and the array goals have no place for one.
- *Arguments.* A circuit-routed function answers the query with every
  argument unbound. A query with bound arguments needs the heap loader
  (`load_args`) on the Python side; not written.
- *PyTorch.* `K.circuit` on a PyTorch context raises
  `NotImplementedError`: Circuit IR has NumPy, JavaScript and JAX
  backends. Another session is adding a PyTorch one; `K.circuit`
  already looks for it (`wam_circuit_py.torch_backend.TorchBackend`,
  a guessed name to be matched to what lands). Waiting on it: the four
  circuit-routed predicates of the demo spec. Nothing in the model
  spec waits on it.
- *Speed and size.* A circuit here is 7,600 to 21,800 operations a
  step and up to 26 steps, to return one or two constants. It is a
  route for what cannot be lowered directly, not a faster one.
- `array_routes.pl` calls three predicates of `wam_circuit_target.pl`
  that the module does not export (`load_args`, `install_code`,
  `circuit_functors`), to build the starting state without running the
  slow Prolog evaluator. Nothing under `src/` was changed.

**Circuit IR straight to CUDA: how big.** (John's question. From what
the Circuit IR backends contain, and from memory for the CUDA side:
not looked up in this session.)

- CUDA does have a layer like LLVM's. NVIDIA's compiler takes NVVM IR,
  which is a subset of LLVM IR, and produces PTX, a virtual assembly
  that is not tied to one card; the driver turns PTX into the card's
  own instructions when the program loads. So the work does not depend
  on the specific hardware, and nobody writes per-card instructions.
- What a backend has to implement is small: six kinds of operation
  (`affine`, `reglu`, `boolean`, `index_read`, `param`, `slot_assign`)
  over a few tables and wires. The NumPy backend is 69 lines and the
  JAX one 185 over a shared 420-line evaluator; the JavaScript emitter
  and runtime are about 800 lines.
- The smallest version emits CUDA C source from the operation list
  (one kernel that runs a step for a batch of queries) and compiles it
  with NVIDIA's compiler: about the size of the JavaScript backend,
  plus a host program and a parity test. Emitting NVVM IR or PTX
  directly is more work for no gain in portability.
- It may not be needed for speed: the JAX backend already runs on a
  GPU through XLA, and the status page lists that GPU benchmark as the
  next step. A hand-written CUDA backend is worth sizing after that
  number exists.

## Half precision and the network's own numbers: fault and fix

Found on the PC's GPU run of the 16-bit check: in a float16 run every
score came out NaN on a tree with a folder of more than 255
neighbours.

**Cause.** Half precision ends at 65,504. `conductance` squares the
degree, so a degree above 255 overflows; the mean of the squares is
then infinite, and every conductance becomes NaN, not only the busy
folder's. Half precision also cannot count past 2,048 by adding ones,
so a larger degree is simply wrong.

**The real tree was never affected.** Its largest degree is 167. The
tree the PC saw it on (degree up to 328) was the random one the check
builds when given no data. The earlier statement here that no run
produced NaN was about the real tree and stands for it.

**Reproduced on CPU before the fix** (`prolog/check_fp16_network.py`,
a made-up tree with one folder of 3,000 children): in a float16
context the degree was wrong by 32%, the prior by 9%, all 3,399
conductances NaN and all 27,200 scores NaN, on both backends.

**The fix, in the spec.** A new declaration:

```prolog
precision(degree, float32).
precision(conductance, float32).
precision(prior, float32).
precision(degree_graph, float32).
precision(conductance_graph, float32).
```

`precision(Rule, float32)` means the rule is computed in at least
32-bit whatever the precision of the run, and its result is handed
back in the run's own precision. `degree` is declared as well as the
two rules asked for, because the count itself goes wrong past 2,048;
the two graph rules have the same arithmetic. The generator lowers a
declared rule with two extra lines (`K.widened("float32")` on entry,
`caller.narrowed(...)` on return). A run that is already 32- or
64-bit gets the same context back, so nothing changes for it. These
rules take no per-item array, so the cost is one array per folder or
per edge, not one per item.

**After the fix** (`results_prolog_fp16_network_cpu.json`):

| Tree | Rule, float16 context | JAX | PyTorch |
| --- | --- | --- | --- |
| Made-up, degree 3,000 | degree | exact | exact |
| | conductance, largest relative error | 1.2e-3 | 1.2e-3 |
| | prior, largest relative error | 2.1e-4 | 2.1e-4 |
| | scores: NaN | 0 of 27,200 | 0 of 27,200 |
| | scores: top-10 shared with float64 | 0.938 | 0.938 |
| Real, degree 167 | conductance, largest relative error | 4.5e-4 (was 1.7e-3) | 4.5e-4 |
| | scores: top-10 shared with float64 | 0.962 | 0.975 |

The limit for the network's numbers is two float16 rounding steps
(2e-3); results come back as float16; float32 and float64 contexts
give what they gave before. `check_arrays.py` (with the trained
checkpoint), `check_cg_zero_rows.py`, `check_sweeps.py` on the real
tree and `check_routes.py` still pass.

**Limits.** The result is still stored in float16 when the run is
float16, so a degree above 65,504 would overflow on the way back; not
reached here (the largest tested is 3,000). The generated text of the
five rules changed, and with it `SPEC_HASH`.

**Not yet run on a GPU.** One command runs this check and the 16-bit
inference, training and memory runs on the real tree with a trained
student, and writes one JSON per step:

```
cd prototypes/embedding_student_sweep
prolog/run_gpu_fp16.sh /path/to/fixture.npz
```

The student is in `checkpoints/` (199 KB). The fixture (43 MB) is not
in the repository; rebuild it with `build_data.py` (Reproduce, step 1).
The runner first compares the rebuilt fixture with
`checkpoints/fixture_fingerprint.json` (text hash, tree, 32 sampled
vector values), so a fixture that differs from the one the student was
trained on is caught before any number is read. Smoke-run here on CPU
with small sizes; the two largest-batch steps were not part of that
smoke run.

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
- The penalty weight and the threshold were not varied. `k` was varied
  only at 64 heads, and the head count at k = 8 only. The routing
  temperature was varied at 64 heads with k = 16 and k = 64; the margin
  loss was tried at 64 heads, k = 12 only.
- The Laplacian comparison uses the spread as a re-ranker only. No
  model was trained against it.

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

# 6. Temperature, learned temperature and margin runs (64 heads).
S=prototypes/embedding_student_sweep/sweep.py
python3 $S --data /tmp/fixture.npz --out /tmp/t.json --heads 64 --k 16 \
    --attend-temperature 0.3 --lams 1.0 --no-baseline --save-dir /tmp/ckpt_t
python3 $S --data /tmp/fixture.npz --out /tmp/l.json --heads 64 --k 16 \
    --learn-temperature --lams 1.0 --no-baseline --save-dir /tmp/ckpt_t
python3 $S --data /tmp/fixture.npz --out /tmp/m.json --heads 64 --k 12 \
    --margin-n 10 --kl-weight 0 --select-hits 10 50 120 \
    --lams 1.0 --no-baseline --save-dir /tmp/ckpt_m
python3 prototypes/embedding_student_sweep/eval_checkpoints.py \
    --data /tmp/fixture.npz --ckpt-dir /tmp/ckpt_t /tmp/ckpt_m \
    --out /tmp/ev.json --items /tmp/items.npz
python3 prototypes/embedding_student_sweep/analyze_recall.py \
    --items prototypes/embedding_student_sweep/test_items_k_sweep.npz /tmp/items.npz \
    --paired-at 10 50 120 --no-matrix --out /tmp/recall2.json

# 7. Hop teacher against the leaky Laplacian spread (no training).
python3 prototypes/embedding_student_sweep/teacher_spread.py \
    --data /tmp/fixture.npz --out /tmp/spread.json --ckpt-dir /tmp/ckpt \
    --edge-weights gloss --all-hypernyms --ranker-temperatures 1 2 \
    --missed 12 --wordnet-noun /path/to/wordnet/data.noun
```

The fresh-split test adds `--split-seed 1 --seeds 1 2 3 4 5
--select-hits 10` to the sweep.py lines of step 6 (KL only, `--margin-n
10 --kl-weight 0`, and `--margin-n 10`), `--split-seed 1` to
eval_checkpoints.py, and then runs `fresh_split_eval.py`. Its files are
`results_fresh_split_training.json`, `results_recall_fresh_split.json`,
`results_fresh_split.json` and `test_items_fresh_split.npz`.

Result files: `results_temperature_sweep.json`,
`results_recall_temperature.json`,
`results_learned_temperature_diagnostic.json`, `results_margin.json`,
`results_recall_margin.json`, `results_teacher_spread.json`,
`results_teacher_spread_all_temperatures.json`, with per-item ranks in
`test_items_temperature.npz` and `test_items_margin.npz`.

The Prolog version of the re-ranker is checked with
`python3 prototypes/embedding_student_sweep/prolog/check_parity.py`
(SWI-Prolog 9, JAX and SciPy; no data files), and with `--data
/tmp/fixture.npz` on the real tree. The array-step spec is checked with
`prolog/check_arrays.py` the same way (it also needs PyTorch). The
kernels written as sweeps are checked with `prolog/check_sweeps.py`.

`make_plots.py` redraws the three PNGs in `plots/` from the committed
result files (it needs matplotlib). The design note built on these
results is `docs/design/TREE_RERANKER_THEORY_AND_RESULTS.md`.

The degree-exponent checks are `degree_exponent_check.py`,
`degree_oversampling_check.py` and `degree_path_check.py` (each with
`--ckpt-dir` of the reserve students and `--reserve 2128`), then
`exponent_and_prior.py` (one student per run with `--only-label`; it
needs about 7 GB, so run one at a time), `degree_leak.py`,
`degree_prior_vs_leak.py`, `degree_base_rate.py` and
`item_count_leak.py` (the last three take `--degree-leak
results_degree_leak.json`). `split_leak.py` takes the same, and
`frozen_readouts.py` adds `--split-leak results_split_leak.json`. `nonlinear_leak.py` takes `--degree-leak` and
`--only-label` (one student per run, about 3 GB each). The
lost-fraction figures in `results_split_leak.json` were computed by a
one-off calculation on the saved predictions and are not regenerated
by `split_leak.py`.

`two_leak.py` takes the same arguments as `background_node.py` and
writes `results_two_leak.json`. `softmax_features.py` takes those
arguments plus `--two-leak results_two_leak.json` and writes
`results_softmax_features.json`.

When several of the re-ranker scripts run at once, set
`OPENBLAS_NUM_THREADS=1`. Without it the sparse solves' BLAS threads
contend and each solve is about 300 times slower (13 s against 0.04 s
for 256 right-hand sides, measured with three other runs on four
cores). The results do not depend on it.

WordNet is at
`raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip`.
