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

## Results: John's 2026-12-19 export

`results_export_coverage.json`. 20,317 PagePearl placements ranked against
all 2,288 folders, frozen encoders, exact folder-id grade (the title-equivalent grade
differs by at most 0.1 point).

| Recorded folder within | e5-small-v2 (deployed) | e5-base-v2 |
|---|---|---|
| top 1 | 16.6% | 18.0% |
| top 5 | 31.1% | 34.8% |
| top 10 | 38.5% | 42.8% |
| top 20 | 45.8% | 51.3% |
| top 50 | 56.4% | 62.3% |
| top 100 | 65.3% | 71.3% |
| median rank | 30 | 18 |
| ≤ 2 hops from the top-1 folder | 33.5% | 36.4% |
| ≤ 2 hops from some top-10 folder | 54.8% | 62.7% |

- "The right folder is on page 1 (top 10)" does not hold for placements in
  general: under half land there with either encoder.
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
