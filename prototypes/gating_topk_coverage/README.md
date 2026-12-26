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


## Folder keywords in the title cloud (default, `--keyword-weight`)

With `--folder-reps` the scorer also measures `cloud_mask_url_keywords`: each
folder's cloud vector mixed with a short keyword text,

    folder vector = unit(unit(cloud) + w * unit(e5(T)))
    T = "passage: " + title + " | " + path + " | " + top-15 TF-IDF keywords

where path is the folder's ancestors, root first, and the keywords come from the
titles filed in it (`folder_keywords.py`). A folder with no titles gets
`title | path`, and one with no cloud left is scored by `T` alone. `w` defaults
to 0.25 and must be finite and at least 0. `--keyword-weight 0` switches the
keywords off: the rep is not measured and every other rep ranks exactly as in
#4547 (a test pins the old code's ranks). The output still gains a `keywords`
metadata block, so it is not byte-identical.

- **Scope:** this is a `--folder-reps` measurement, not a replacement for the
  other reps or for any downstream filing gate. It is measured by default for
  whatever encoder is used, but its gain is established only for e5-base-v2 at
  the pinned revision below. The CLI's default encoder is e5-small-v2, and
  nothing here says keywords help there.

- **Held out:** for each ranked bookmark, `T` of every folder holding its URL is
  rebuilt without those placements' titles, so its own titles never reach its
  answer folder's keywords.
- **Not strict leave-one-out:** document frequencies (IDF) come from all titles
  being scored, the held-out bookmark's included, so it can still change which
  terms make another folder's top 15 and their order. A duplicate title under
  another URL, or the folder and path names, can also carry its words. This is
  a transductive approximation for a retrospective CLI. It is not a
  reproduction of the confirmatory test, which built `T` from retained titles
  only. A strictly held-out evaluation would freeze IDF on the retained corpus.
- **Encoded once:** masked `T` strings are built once per (URL, folder), or per
  placement for a bookmark with no URL, and each distinct string is encoded
  once. `keywords.encode_counts` records the counts.
- **Recorded:** the output's `keywords` block records the weight, the extraction
  version, the extraction digest, the source digests it was ported from and
  the encoder revision.

The extraction is ported unchanged from the confirmatory test's
`editorial_diagnostic.py` (sha256 `c52cc089…`). On John's export it gives the
same keyword list for all 1,948 folders that have titles.

### Why: the confirmatory keyword test (2026-12-25, John's export)

- **Plan:** written and hashed before the run, at 21:31:40Z (sha256
  `28e8eaad…2edd0`).
- **Setup:** 1,000 fresh held-out bookmarks were ranked over all 2,288 folders,
  scored by e5-base-v2 at pinned revision `f52bf8ec`. A is the #4547 title
  cloud (`cloud_mask_url`) with those bookmarks removed. B is A with keywords
  at w = 0.25, extracted from the retained titles only.
- **Primary:** hit@10 rose from 0.654 to 0.688, +3.4 points, with a 95%
  interval of [+1.6, +5.3] (folder-clustered bootstrap, 2,000 resamples). The
  whole interval is above zero, so by the plan's rule keywords help.
- **Secondary:** hit@50 +2.5 points. Leaving out the 36 queries caught by
  either same-folder check (the held-out title or URL appears in its own
  folder's `T`, or it duplicates a bookmark kept in that folder), hit@10 is
  still +3.5.
- **Ground truth:** the recorded placement. These numbers say how often the
  scorer recovers where John filed a bookmark. They make no claim about
  bookmarks that are genuinely misfiled, and none about hit@1, whose interval
  includes zero.
- **Receipt:** `results_keyword_test.json` holds counts, rates and hashes only.

Two earlier, exploratory runs on the same export led to this test:

- **Editorial test:** adding model-written folder editorials to the cloud at
  full weight, unit(unit(cloud) + unit(e5(editorial))), failed: hit@10 −6.4
  points [−10.1, −2.8] over 800 queries.
- **Editorial diagnostic:** mixing a weighted text vector into the cloud
  helped, and keyword text did about as well as the editorials. That is why
  keywords were the confirmatory test.

Editorials are not part of this scorer. Whether they add anything on top of
keywords would be a later, opt-in experiment.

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

## Joint training: e5's top query block and a filing softmax (`joint_softmax.py`)

Status: seed 0 run (results below). #4560 kept e5 frozen and tuned
one number, the title/cloud weight. This run asks how much a learned scorer
adds (A1), and how much more one trained top block of e5's query tower adds
on top of it (A2), on the same held-out bookmarks. The plan was reviewed by
dot before the code; the points below include that review.

- **Split:** #4560's outer split exactly (URL groups, `sha256(seed:key)`
  below `--test-frac` 0.2 held out). Inside the training side, URL groups with
  `sha256(val:seed:key)` below `--val-frac` 0.1 are the validation set; the
  rest is the *fit* side. Folder clouds, placement counts, neighbour features
  and tuned weights come from fit groups only. Validation picks the epoch, and
  held-out rows are scored once, after the best validation state is restored.
- **Towers:** folder titles and the bookmark titles that make the clouds are
  frozen `passage:` vectors from the pinned snapshot (sentence-transformers,
  as in #4560). Only the query tower's top block (layer 12 of 12) trains; the
  hidden states entering it are cached once per query in host RAM. Nothing
  trained moves a folder vector or a cloud. A shared block with clouds
  rebuilt each epoch is deferred until the query-only result is in.
- **Scorer:** a softmax over every folder, logit
  `b_t*t + b_c*c + b_h*h + b_nc*nb_c + b_nt*nb_t + b_n*log(1 + n)`.
  `t` is cos(query, folder title); `c` is cos(query, folder cloud) where the
  folder has a cloud, else `t` (#4560's fallback, so the initial score is
  exactly its mix divided by T); `h` is 1 where the folder has a cloud;
  `nb_c` is the largest `c` among 1-hop neighbours (RefPearl parent and
  children) that have a cloud, the folder's own `c` when none does; `nb_t`
  is the largest neighbour `t`, the folder's own `t` when it has no
  neighbour; `n` is the folder's fit placements. For a fit query, its whole
  URL group is taken out of every cloud, count and neighbour feature first;
  a cloud emptied that way counts as missing. Initialised at
  `b_t = (1 - w)/T`, `b_c = w/T`, the rest 0, with `w` tuned on fit groups
  and `1/T = 50`. Both A1 and A2 start at the hit@10-tuned fit-only weight,
  since hit@10 is the primary endpoint (fixed before any run). The scorer runs
  in fp64 (title cosine in fp32, as in `score_queries`) for both arms. Loss: cross-entropy on the recorded folder (exact
  placement). A1 − A0m measures the whole learned scorer, not the softmax on
  its own.
- **Arms per split seed:** `A0_historical` is #4560's tuned mix with all
  outer-training groups (it must reproduce `results_export_heldout.json`;
  `--parity-json` checks it). `A0m_tuned_hit50` and `A0m_tuned_hit10` are
  the same mix on fit-only clouds with `w` tuned on fit hit@50 or hit@10:
  the matched baselines. `A1` is the learned scorer on frozen e5 (the cached
  path, no training). `A2` is the learned scorer and the top query block,
  trained jointly.
- **Ranks and metrics:** #4560's rank rule (ties go to the lower folder
  index). Held-out hit@1/5/10/20/50/100, median rank, URL-macro hit@10, and
  any-home hits (best rank over every recorded folder of the held-out URL) as
  a secondary metric; training never uses any-home labels. Paired
  differences resample whole URL groups (2,000 draws).
- **Decision rule (pre-declared):** on split seed 0, A2 − A1 held-out
  hit@10 with its 95% interval; above 0 means the trained block helps.
  A1 − A0m is reported the same way. Seeds 1 to 4 are descriptive: they
  share most of their data, so this is a paired retrospective experiment,
  not a new confirmation.
- **Not in this run:** gate calibration bands. The learned logits are not
  the old cosine mix, so #4560's band edges do not carry over, and new bands
  need their own group split after the ranker and epoch are fixed.
- **Gates (the run stops):** A0_historical differs from the
  `--parity-json` reference in counts or tuned weight; the cached path's
  minimum cosine to the full forward pass or to the sentence-transformers
  vectors is below 0.999; A1 and A2 disagree on any validation rank at
  initialisation; a loss or gradient is not finite; a folder score is not
  finite when ranks are taken (a NaN at the target would otherwise read as
  rank 1); the block gets no non-zero data-loss gradient on A2's first step
  (checked before AdamW, whose weight decay moves weights even on a zero
  gradient); A1's frozen block gets a gradient or changes. The cache checks
  use the raw cosines, before rounding. A1 and A2 also report validation rank mismatches and hit@10
  flips against A0m at initialisation, and how far one block weight moved
  (zero for A1). Selection: patience 6 on validation hit@10, at most 30
  epochs, the earliest best epoch, epoch 0 (initialisation) included.
- **Memory:** `--batch` 256 is the effective batch, made of
  `--micro-batch` pieces (default 64) with gradient accumulation. The cache
  holds actual token spans only (fp32 by default, `--cache-dtype fp16` to
  halve it). `--empty-cache` calls `torch.cuda.empty_cache()` after each
  encoder pass and step; a `--smoke` run with and without it reports peak GPU
  memory (peak stats reset per arm and phase), whole-process max RSS and wall
  time, for A1 and A2, and how far the softmax weights and one block weight
  moved. `--cache-batch` sets the cache-build batch (64). `--check-only` builds the cache and checks
  the cached path against the full forward pass and against the
  sentence-transformers vectors, then stops. A1 and A2 also report how many
  validation ranks differ from A0m at initialisation.
- **Output:** counts only (hits, medians, paired differences with
  intervals, learned weights, epochs, memory). No titles, URLs, ids or
  per-bookmark rows, and no trained weights are written; the best state is
  kept in memory. The export stays on the PC.

```bash
REV=f52bf8ec8c7124536f0efb74aca902b2995e5bcd
HF_HUB_OFFLINE=1 python3 joint_softmax.py /path/to/export.rdf --device cuda \
    --revision $REV --check-only --out /tmp/joint_check.json
HF_HUB_OFFLINE=1 python3 joint_softmax.py /path/to/export.rdf --device cuda \
    --revision $REV --smoke 20 [--empty-cache] --out /tmp/joint_smoke.json
HF_HUB_OFFLINE=1 python3 joint_softmax.py /path/to/export.rdf --device cuda \
    --revision $REV --seed 0 --parity-json results_export_heldout.json \
    --out results_export_joint.json
python3 -m pytest -q test_joint_softmax.py    # CPU, made-up export, no weights
```

### Results: seed 0 on John's 2026-12-19 export

`results_export_joint.json`, run at bb7480a on John's PC (GTX 1660 SUPER,
`--empty-cache`, 534 s in all), e5-base-v2 at the pinned revision. Split
seed 0: 14,652 fit, 1,601 validation and 4,064 held-out placements (12,847,
1,419 and 3,566 URL groups). For 212 held-out placements the folder has no
fit-side cloud.

- **Gates:** A0_historical reproduces #4560's seed-0 held-out counts exactly
  (weight 0.7, hit@1 to hit@100). Cached path vs full forward pass, minimum
  cosine 0.9999998; vs sentence-transformers 0.9999999. A1 and A2 start with
  0 validation rank mismatches and 0 hit@10 flips against A0m.
- **Cache:** 197,200 tokens (median 8 per query, p99 29, max 214), 606 MB in
  fp32. Peak GPU allocated about 2.0 GiB in every phase; process max RSS
  3.0 GiB.

Held-out, exact folder (4,064 placements):

| Arm | top 1 | top 10 | top 50 | median rank | URL-macro top 10 | any home, top 10 |
|---|---|---|---|---|---|---|
| A0m, w tuned on fit hit@50 (0.7) | 27.7% | 65.0% | 84.4% | 5 | 65.4% | 69.5% |
| A0m, w tuned on fit hit@10 (0.8) | 27.8% | 65.5% | 84.1% | 4 | 65.8% | 69.8% |
| A1: learned scorer, frozen e5 | 28.4% | 64.7% | 84.6% | 4 | 65.0% | 69.3% |
| A2: learned scorer + trained query block | **33.1%** | **72.0%** | **89.8%** | 3 | 72.6% | 76.4% |

(A0_historical, all outer-training groups: 2,651 of 4,064 at top 10, 65.2%.)

Paired held-out differences, 95% interval from 2,000 resamples of URL
groups:

| Difference | top 10 | top 50 |
|---|---|---|
| A2 − A1 (the pre-declared rule) | **+7.3 pts (+6.3 to +8.3)** | +5.2 (+4.4 to +6.1) |
| A1 − A0m (hit@10 w) | −0.7 (−1.6 to +0.2) | +0.5 (−0.2 to +1.1) |
| A2 − A0m (hit@50 w) | +7.0 (+5.9 to +8.1) | +5.5 (+4.6 to +6.4) |
| A2 − A0m (hit@10 w) | +6.5 (+5.4 to +7.7) | +5.7 (+4.8 to +6.6) |

- **The rule passes:** on split seed 0, adapting the query block jointly
  with the scorer helps over the same learned scorer on frozen queries, by
  7.3 points of held-out hit@10.
- **A1 shows no demonstrated gain** over the tuned mix: it picked epoch 3 of
  9 (validation hit@10 1,049 vs 1,047 at init). Its weights moved toward the
  neighbour features (`nb_c` 6.6, `nb_t` 6.9) without changing held-out
  coverage. This does not show that the scorer contributes nothing inside A2,
  or that the whole gain is the block's alone; that would need an arm with
  the adapted block and a fixed mix.
- **A2 reached the epoch cap before patience triggered:** best validation
  epoch 26 of 30 (validation hit@10 1,047 at init, 1,168 at epoch 26), with
  the curve flattening from about epoch 20. A longer schedule would be a
  separate, registered comparison; seed 0's held-out set has been seen, so
  any longer-run comparison on it is exploratory. Learned weights:
  `t` 27.0, `c` 60.8, `h` −0.38, `nb_c` 11.2, `nb_t` 10.7, `log1p_n` 0.85.
- **Guards added after this run:** dot asked for the non-finite score,
  data-loss gradient and frozen-block guards listed above. Seed 0 was rerun
  with the same settings at the guarded head (d52f513, results 6dcd1bf):
  every gate passed, and the held-out counts of A0m, A1 and A2 and the
  decision interval match the first run exactly. A2's block changed in
  training and in the selected state (epoch 26); A1's did not change.
- **Scope:** one outer split and one training seed. The interval is
  grouped-placement uncertainty for this fitted model on this split, not a
  guarantee over new splits, training seeds or later filings; seeds 1 to 4
  would be descriptive. Exploratory and retrospective, as in #4560.
