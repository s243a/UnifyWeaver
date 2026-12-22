# Top-k coverage of recorded filings (gating step 1)

Measures how often the folder a bookmark was actually filed in lands in the
ranker's top k, over every folder in a Pearltrees RDF export. These numbers back
set statements such as "the right folder is likely in the top 10", which the
three-valued gating note uses as its first calibrated verdict
(PyroLogi `proposals/gating/three_valued_gating_logic.md`, section 4).

## What it reports

The unit is a PagePearl placement (one bookmark in one folder), not a unique
bookmark: a URL filed in two folders counts twice. The `catalog` block reports
what was excluded (placements whose folder is missing from the export,
untitled placements) and how many URLs repeat.

For each encoder (default `intfloat/e5-small-v2`, the deployed filing baseline),
with the Hub revision it ran at:

- `hit_at_exact`: placements whose recorded folder id is within the top k, for
  k = 1, 5, 10, 20, 50, 100.
- `hit_at_exact_url_once_in_export`: the same, only for placements whose URL
  occurs once among all PagePearls in the export.
- `hit_at_title_equivalent_sensitivity`: crediting any folder with the same
  normalised title (an empty title gets exact-id credit only). A sensitivity
  check only; the grade is the folder id.
- `top1_to_true_hops`: hop distance on the folder hierarchy (from RefPearls)
  between the ranker's top folder and the recorded folder. This tests the
  observation that the right folder is usually within two hops of the top pick.
  The hierarchy is checked first: folders with two different parents or on a
  parent cycle, and their descendants, are unverified, and rows that touch
  them are left out of the hop metrics and counted.
- `true_within_2_hops_of_any_verified_top10`: the recorded folder is at most two
  hops from at least one verified top-10 folder.
- `by_top1_score_decile`: the hit counts split by deciles of the top-1 cosine, as
  raw material for score-band calibration later.

The catalog is structural: every folder in the export, with no filtering by
bookmark count or placement. Nothing is trained, so there is no split.

Ground truth is the recorded destination, which is one acceptable folder, not
every folder where a bookmark would fit. Coverage here is therefore a lower bound
on "an acceptable folder is in the top k".

## Privacy

The output is aggregate counts only: no titles, URLs, ids, account fields or
per-bookmark rows. Run it where the export lives and keep the export and any
embedding caches off GitHub. The tests use a made-up export and a weightless
hashing encoder (`--model fake:64`).

## Run

```bash
HF_HUB_OFFLINE=1 python3 topk_coverage.py /path/to/export.rdf --out coverage.json \
    --model intfloat/e5-small-v2 --model intfloat/e5-base-v2
python3 -m pytest -q test_topk_coverage.py
```

### Folder title vs title cloud (`--folder-reps`)

`--folder-reps` adds a comparison of four ways to represent a folder, on the
same placements and the same encoder:

- **title**: the folder title, as above (its counts must equal the main table).
- **cloud_mask_own**: the folder's title cloud, the mean of the `passage:`
  embeddings of the titles filed in it, with the placement being ranked left
  out of its own folder.
- **cloud_mask_url**: the same, but every placement of the ranked bookmark's
  URL is left out of every folder, so a bookmark filed twice cannot find its
  twin. This is the stricter number.
- **title_plus_cloud_mask_url**: the mean of the title and cloud_mask_url
  cosines; the title alone where a folder has no cloud.

A folder with no bookmark left in its cloud is ranked below every folder that
has one. When such a folder is the answer, the placement is unscorable: a miss
at every k, however large. Grades: exact folder id, with title-equivalent and
any-home (any folder that holds the same URL, counting untitled placements
too) as sensitivity checks. auto-search-grammar Track G used any-home
credit, so that column is the one to set beside its numbers.

```bash
HF_HUB_OFFLINE=1 python3 topk_coverage.py /path/to/export.rdf --folder-reps \
    --model intfloat/e5-small-v2 --model intfloat/e5-base-v2 \
    --revision ffb93f3bd4047442299a41ebb6fa998a38507c52 \
    --revision f52bf8ec8c7124536f0efb74aca902b2995e5bcd \
    --out results_export_folder_reps.json
```

## Results: John's 2026-12-19 export

`results_export_coverage.json`, run at 3a38c40 on John's PC (CPU), with
e5-small-v2 at Hub commit `ffb93f3bd4047442299a41ebb6fa998a38507c52` and
e5-base-v2 at `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`. The counts match the
earlier GPU run and the 9016ecf cross-check exactly.

The export: 20,317 PagePearl placements, none excluded, ranked against all
2,288 folders. 17,832 distinct normalised URLs; 1,951 URLs are placed more than
once (4,436 placements), and 206 placements repeat a URL already in the same
folder. The RefPearl
hierarchy has no conflicting parents and no cycles, so no row is left out of the
hop metrics. Exact folder-id grade; the title-equivalent grade differs by at
most 0.23 points.

| Recorded folder within | e5-small-v2 (deployed) | e5-base-v2 | e5-base-v2, URL once in export (15,881) |
|---|---|---|---|
| top 1 | 16.6% | 18.0% | 17.5% |
| top 5 | 31.1% | 34.8% | 34.1% |
| top 10 | 38.5% | 42.8% | 42.3% |
| top 20 | 45.8% | 51.3% | 50.5% |
| top 50 | 56.4% | 62.3% | 61.2% |
| top 100 | 65.3% | 71.3% | 70.0% |
| median rank | 30 | 18 | |
| ≤ 2 hops from the top-1 folder | 33.6% | 36.4% | |
| ≤ 2 hops from some top-10 folder | 54.8% | 62.7% | |

- "The right folder is on page 1 (top 10)" does not hold for placements in
  general: under half land there with either encoder. Restricted to
  placements whose URL occurs once, e5-base goes from 42.8% to 42.3% at top
  10 and from 62.3% to 61.2% at top 50: a small difference, not evidence of
  no effect.
- The top-1 cosine separates easy from hard placements. For e5-base the
  top-10 rate rises from 13.9% in the lowest tenth of top-1 scores to 76.6%
  in the highest; the top-50 rate from 35.7% to 87.3%.
- Two-hop locality around the single top pick covers about a third of
  filings. Within two hops of any top-10 folder covers 54.8% (e5-small) and
  62.7% (e5-base), against top-50 coverage of 56.4% and 62.3%. That is
  reachability: the two-hop neighbourhoods are not counted or capped, so it is
  not a comparison at the same list size.

Applying the gating rule (more than 95% posterior mass above 75%, or below
25%, Beta(1,1) prior; PyroLogi `soft_verdict/2`) to each top-1 score decile,
for the claim "the recorded folder is in the top k":

| Claim | e5-small-v2 | e5-base-v2 |
|---|---|---|
| in top 10 | unlikely in deciles 1-3, unknown elsewhere (top decile 76.0%, mass 0.84) | unlikely in deciles 1-2, unknown elsewhere (top decile 76.6%, mass 0.95, just short) |
| in top 50 | unlikely in decile 1, likely in deciles 9-10 | likely in deciles 8-10 |

These are descriptive: the decile edges come from the same data and nothing
was held out. A calibrated gate needs the bookmark-grouped split described
in the gating note.

## Results: folder title vs title cloud (same export)

`results_export_folder_reps.json`, run at 3b2e4a4 on John's PC (CPU), same
encoders and revisions as above. A rerun at f825067, after the unscorable and
any-home fixes, gave a byte-identical file: this export has no untitled
placements, and no reported k reaches the 2,288-folder catalog. Each model's `title` rep reproduces its
main-table counts exactly. Exact folder-id grade over all 20,317 placements
and all 2,288 folders; "cloud" is the URL-masked title cloud unless named.

| Recorded folder within | e5-small title | e5-small cloud | e5-base title | e5-base cloud | e5-base title + cloud |
|---|---|---|---|---|---|
| top 1 | 16.6% | 22.7% | 18.0% | 26.9% | 24.7% |
| top 10 | 38.5% | 56.4% | 42.8% | 63.0% | 60.9% |
| top 50 | 56.4% | 75.8% | 62.3% | 81.3% | 82.4% |
| top 100 | 65.3% | 83.5% | 71.3% | 87.3% | 89.2% |
| median rank | 30 | 7 | 18 | 5 | 5 |

- The title cloud lifts top-10 coverage by about 18 points (e5-small) and 20
  points (e5-base), and cuts the median rank from 18 to 5 for e5-base.
- Masking every placement of the same URL, rather than only the placement
  being ranked, changes top 10 by at most 0.1 points: twins filed in two
  folders do not explain the gain.
- Averaging title and cloud cosines is worse than the cloud alone at top 10
  (60.9% against 63.0% for e5-base) and better further down (89.2% against
  87.3% at top 100). A tuned weight might do better; none was tried.
- 793 placements (3.9%) are the only bookmark in their folder, so a cloud
  alone can never find them: all 793 are unscorable in the cloud columns (797
  under the URL mask). 340 folders hold no bookmark at all.
- Any-home grade (credit for any folder holding the same URL), the grade that
  auto-search-grammar Track G used: e5-base cloud 66.9% at top 10, 83.2% at
  top 50; title 47.4% and 65.8%. Track G's unfitted centroid cosine was 68.9%
  at top 10, on 916 held-out bookmarks against 1,449 folders. The cloud closes
  much of the gap numerically, but on a different catalog and split.
- On placements whose URL occurs once (15,881), e5-base cloud is 63.0% at top
  10 and 80.1% at top 50, the same as on all placements at top 10.

Each query's URL was left out of its cloud comparison, but there was no
temporal or independent test set: all other filings in the snapshot were
available. These are retrospective numbers, not prospective filing accuracy.


## Held-out calibration of the gate (`calibrate_heldout.py`)

The verdict table above reads its decile edges, clouds and verdicts off the
same placements it scores. `calibrate_heldout.py` fits them on one side of a
split and checks the claim "the recorded folder is likely in the top k" on the
other.

- **Split:** by bookmark. Placements are grouped by normalised URL, so every
  copy of a link lands on the same side; a placement without a URL is its own
  group. A group is held out when `sha256(seed:key)` falls below
  `--test-frac` (default 0.2). The export has no filing dates, so the split is
  random, not temporal. Default seeds 0 to 4.
- **Fit side:** folder clouds from training placements only. A mixing weight
  `w` on a grid of 0, 0.1, ..., 1 is picked to maximise training top-k hits
  (`--tune-k`, default 50), each training query ranked with every placement of
  its URL left out of every cloud. The folder score is
  `(1 - w) * cos(title) + w * cos(cloud)`, and the title cosine alone where the
  folder has no cloud, so `w = 0` is the title ranker and `w = 1` is the cloud
  with a title fallback (not the "rank last" rule of `--folder-reps`). Band
  edges are quantiles of the training top-1 score (`--bins`, default 10), and
  each band gets the training soft verdict for "in the top k" (Beta(1,1),
  likely when more than 95% of the mass is above 75%).
- **Held-out side:** each held-out placement is ranked with the training
  clouds as they are (no held-out bookmark is in any cloud), binned with the
  training edges, and counted. For every band the training side calls likely,
  `claim_holds_on_heldout` says whether the held-out rate is at least 75%
  (null when the band has no held-out rows: not evaluated, not a miss), next
  to the band's held-out hits and total. This is a descriptive check: the 95%
  is the training posterior cutoff, not a target for how many bands pass.

Reps reported per split: `title` (w = 0), `cloud` (w = 1) and `tuned`, for
k = 10 and k = 50. Counts only, as above. With nothing held out, `w = 0` and
`w = 0.5` reproduce the `title` and `title_plus_cloud_mask_url` ranks of
`--folder-reps` exactly (tested).

```bash
HF_HUB_OFFLINE=1 python3 calibrate_heldout.py /path/to/export.rdf \
    --model intfloat/e5-small-v2 --model intfloat/e5-base-v2 \
    --revision ffb93f3bd4047442299a41ebb6fa998a38507c52 \
    --revision f52bf8ec8c7124536f0efb74aca902b2995e5bcd \
    --out results_export_heldout.json
python3 -I calibrate_heldout.py results_export_heldout.json --summarize  # pooled bands
python3 -m pytest -q test_calibrate_heldout.py
```

### Results: held-out check on John's 2026-12-19 export

`results_export_heldout.json`, run at c39859d on John's PC (CPU), same encoders
and Hub revisions as above, seeds 0 to 4, 20% of URL groups held out (about
4,060 of the 20,317 placements per seed). The pooled claim counts below come
from `--summarize` on that file; they are computed from its per-band counts,
so they need no rerun. For about 200 held-out placements per seed (4.4% to
5.3%), the folder holds no training placement, so it has no training cloud and
is scored by its title.

Held-out coverage, mean over the 5 seeds (exact folder id):

| Recorded folder within | e5-small title | e5-small cloud | e5-small tuned (w = 0.8) | e5-base title | e5-base cloud | e5-base tuned (w = 0.7 to 0.8) |
|---|---|---|---|---|---|---|
| top 10 | 38.0% | 57.0% | 58.7% | 42.6% | 63.7% | 64.9% |
| top 50 | 56.1% | 77.3% | 78.8% | 62.7% | 82.8% | 84.3% |

The tuned weight came out at 0.8 for every e5-small seed and at 0.7 or 0.8 for
e5-base (0.7 and 0.8 tie on two seeds, and the smaller weight is taken). The
held-out numbers sit within 1.5 points of the no-split numbers in the previous
section (the cloud columns here fall back to the title instead of ranking a
cloudless folder last), so the cloud gain holds on bookmarks the clouds never
saw.

**The gate on held-out bookmarks.** With e5-base and the tuned ranker, the
training side calls "likely in the top 50" (Beta(1,1), more than 95% of the
mass above 75%) for bands holding 78% of held-out placements on average, and
87.9% of those placements (13,947 of 15,871 over the 5 seeds) have the
recorded folder in the top 50. Per seed, that rate is 87.5% to 88.8%. 38 of
the 39 likely bands reach 75% on the held-out side; the other is at 73.4%
(303 of 413), against 78.6% on training.

Per rep, pooled over the 5 seeds (held-out hits among placements in likely
bands, and how many of those bands reach 75%; no likely band was empty, so
every band was evaluated):

| Claim | Rep | e5-small: called likely, hit rate, bands ≥ 75% | e5-base: called likely, hit rate, bands ≥ 75% |
|---|---|---|---|
| in top 50 | title | 19%, 83.4%, 10 of 10 | 29%, 84.7%, 15 of 15 |
| in top 50 | cloud | 59%, 86.8%, 30 of 30 | 70%, 88.1%, 35 of 35 |
| in top 50 | tuned | 59%, 88.8%, 30 of 30 | 78%, 87.9%, 38 of 39 |
| in top 10 | title | none | 2%, 74.3%, 0 of 1 |
| in top 10 | cloud | 10%, 79.0%, 5 of 5 | 20%, 82.0%, 10 of 10 |
| in top 10 | tuned | 14%, 77.3%, 6 of 7 | 34%, 79.9%, 14 of 17 |

- The band counts are descriptive. The seeds share most of their data, and
  the bands, reps and models overlap, so the checks are not independent trials
  and their tally is not a calibration test, even for one seed. For
  uncertainty around a rate, resample whole URL groups within one evaluation
  split.
- For top 10, 4 of the tuned mix's 24 likely bands fall short, each by one or
  two points (73.2% to 74.4% held-out, against 77.3% to 79.0% on training).
  The weight was tuned for top 50, so this run does not show that reusing the
  training side for the weight and the bands caused those misses.
- This is an exploratory, retrospective check. For a gate to rely on: fix the
  ranker first, fit the bands on separate URL groups, and keep a new test set
  untouched. Until there is a later export, it measures the recorded folder
  in the same snapshot, not prospective filing accuracy. The split is by URL
  and random; the export has no filing dates.

## Plan: e5's top block and the filing softmax trained together (`joint_softmax.py`)

Status: plan, not run. #4560 used frozen e5 and tuned one number, the
title/cloud weight. This run asks how much a learned scorer adds, and how
much more a trained top e5 block adds on top of it, on the same held-out
bookmarks.

- **Split:** exactly #4560's: URL groups, `sha256(seed:key) < 0.2` held
  out, seeds 0 to 4. Inside the training side, 10% of URL groups (hash with
  a separate salt) form a validation set for epoch selection. Held-out rows
  are scored once, after selection.
- **Towers:** e5-base-v2 at the pinned revision. Only the *query* tower's
  top block (layer 12 of 12) trains; the `passage:` side (folder titles and
  the bookmark titles that make the clouds) is a frozen copy of the same
  snapshot, as in the student-model runs. So folder title vectors and
  clouds are computed once per split from training placements, and nothing
  trained can move them. (If the block were shared, the clouds would have to
  be rebuilt from training placements every epoch; that is an optional arm,
  below.)
- **Scorer:** a softmax over all 2,288 folders with logit
  `b_t*t + b_c*c + b_h*h + b_nc*nb_c + b_nt*nb_t + b_n*log(1+n)`, where
  `t` = cos(query, folder title), `c` = cos(query, folder cloud) (0 when the
  folder has no training cloud), `h` = has-a-cloud indicator, `nb_c` and
  `nb_t` = the largest `c` and `t` among the folder's 1-hop neighbours on
  the RefPearl hierarchy (parent and children), `n` = training placements in
  the folder. Initialised at the tuned #4560 mix (`b_t = (1-w)/T`,
  `b_c = w/T`, others 0). Loss: cross-entropy on the recorded folder. For a
  training query, every placement of its own URL is taken out of every
  cloud (and so out of `nb_c` and `n`), as in `calibrate_heldout.py`.
- **Arms, per split seed:** A0 frozen e5 + tuned mix (must reproduce
  #4560's held-out counts exactly; a parity check), A1 frozen e5 + learned
  softmax, A2 trained query block + learned softmax, fitted jointly.
  Optional A3: shared block (both towers), clouds rebuilt each epoch.
- **Memory:** hidden states entering layer 12 cached once per query in host
  RAM (fp16), so each step runs one block; `torch.cuda.empty_cache()` after
  each encoder pass and optimizer step, built into the script. A smoke run
  reports peak allocated memory before the real run.
- **Training:** AdamW lr 1e-5 (block), Adam 0.05 (softmax weights), batch
  256, up to 30 epochs, select by validation hit@10. Seeds 0 to 4.
- **Decision rule (pre-declared):** on split seed 0, A2 − A1 held-out
  hit@10, paired per placement, 95% bootstrap over URL groups; the block
  helps if the interval is above 0. A1 − A0 is reported the same way. Seeds
  1 to 4 are descriptive (they share most of their data).
- **Output:** counts only (hits at each k, medians, paired differences with
  intervals, learned weights, epochs chosen, peak memory). No titles, URLs,
  ids or per-bookmark rows, and no trained weights are saved. The export
  stays on the PC.
