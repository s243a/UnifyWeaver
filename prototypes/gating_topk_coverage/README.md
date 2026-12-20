# Top-k coverage of recorded filings (gating step 1)

Measures how often the folder a bookmark was actually filed in lands in the
ranker's top k, over every folder in a Pearltrees RDF export. These numbers back
set statements such as "the right folder is likely in the top 10", which the
three-valued gating note uses as its first calibrated verdict
(PyroLogi `proposals/gating/three_valued_gating_logic.md`, section 4).

## What it reports

For each encoder (default `intfloat/e5-small-v2`, the deployed filing baseline):

- `hit_at_exact`: bookmarks whose recorded folder id is within the top k, for
  k = 1, 5, 10, 20, 50, 100.
- `hit_at_title_equivalent`: the same, crediting any folder with the same
  normalised title (sensitivity grade; the primary grade is the folder id).
- `top1_to_true_hops`: hop distance on the folder hierarchy (from RefPearls)
  between the ranker's top folder and the recorded folder. This tests the
  observation that the right folder is usually within two hops of the top pick.
- `true_within_2_hops_of_any_top10`: the recorded folder is at most two hops from
  at least one top-10 folder.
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
