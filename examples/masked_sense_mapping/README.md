# Masked-context sense mapping (first CPU slice)

The code for [the masked-context sense proposal](https://github.com/s243a/UnifyWeaver/pull/4583)
(`docs/proposals/MASKED_CONTEXT_SENSE_MAPPING.md`, draft #4583): read BERT's state at the
`[MASK]` slot and pick one of the known word's declared senses, each sense vector built by
turning the word vector toward its concept anchor. Builds on #4578 (a priori senses) and
#4579 (observed senses).

**Status: plumbing only.** Nothing here has been run on a real model, and the corpus is the
#4579 compatibility fixture. The preregistered experiment needs the widened inventory, the
model-reviewed fresh corpus and the locked preregistration first (proposal §3).

## The head

One attention head. Query `q = unit(W h + b)` from the masked-slot state `h`; keys are the
word's candidate senses `S(w)`; the softmax over `S(w)` at temperature τ is the gate.

| Arm | Keys | Values |
|---|---|---|
| `word` | base word direction (θ = 0) | = keys |
| `anchor` | anchor direction (θ = α) | = keys |
| `halfway` | `unit(u + v)` (θ = α/2), **primary** | = keys |
| `learned` | one signed θ per concept, \|θ\| ≤ π/2, preregistered init = half the mean α | = keys |
| `fraction` | θ = f_c α, f_c ∈ [0, 1] (ablation) | = keys |
| `untied_sense` | a learned unit key per word sense | halfway, fixed |
| `untied_concept` | one learned unit key per concept, shared across words | halfway, fixed |

Untied arms share identical fixed values, so only routing differs; `dk` (an integer in [1, D],
default D) sets the key size for the compression ablation, through one fixed orthonormal map per
`proj_seed` (both untied arms get the same map; its seed and hash are reported). Every key is a
unit vector like the query; a zero or nonfinite key, query, logit, loss or gradient is refused.
Cross entropy uses logsumexp, so a near-certain wrong answer at low τ stays finite. Every arm
uses the same full-batch Adam, epochs and stopping rule (best validation loss).

The abstention threshold is set on validation data only: the lowest confidence whose answered
accuracy reaches the target (default 95%) with at least `min_rows` answered rows from
`min_families` families. If none qualifies, the threshold is `null` with status
`none_reached` and the head answers nothing. Held-out results report coverage and accuracy, not
a reliability claim.

`predict(h, word)` reads nothing else (no register, gold sense, concept, unmasked state or
grammar verdict) and returns the distribution, the selected sense id or `None`, the selected
vector, the probability-weighted `soft` vector (exploratory, never a selection), the confidence,
a reason (`selected`, `abstain`, `tie`, `collision`, `one_sense_inventory`) and, whenever no
sense is selected, the base direction as an explicit `fallback`. `ceilings()` gives each word's
pairwise confidence ceiling `2 sin(φ/2)/τ`. `evaluate` reports tie-adjusted unconditional top-1
(a tie or collision shared by k senses gives 1/k credit) beside answered accuracy and
matched-coverage accuracy, which counts only resolved rows, is unavailable when they cannot reach
the coverage, and gives a confidence tie at the cutoff its mean credit. Every figure is also given per word and per word sense, and `primary_words` (default `sick`, `cool` in `run.py`) get their own macro average, so the POS controls `can` and `fly` cannot carry a sense result. The macro is available only when every primary word and each of its declared senses is in the evaluated rows; otherwise only a `descriptive_partial` is given. `threshold_policy` (`overall` or `primary`, recorded in the output) says whether the validation threshold is fitted on every multi-sense word or the primary words alone.

Training support counts are contrastive: only rows from a word with two or more senses whose keys
differ move a shared angle or key (a one-sense word has zero gradient). `run.py` logs positives per
sense, contrastive rows per concept and each shared parameter's gradient norm at init, and refuses
a run where a rotating concept has fewer than `min_contrastive` contrastive rows.

Senses with no anchor (`sick/ill`, `can/*`, `fly/*` in the fixture) keep the base direction, so in
the tied arms `can` and `fly` have colliding keys and are reported unresolved, not decided by
dictionary order. The anchors' own senses are one-sense inventories.

## Files

- `geometry.py`: plane, rotation, targets and their reasons (`no_anchor`, `self_anchor`,
  `near_parallel`, `antipodal` flagged, `invalid_anchor`; zero or nonfinite base refused),
  `pair_ceiling`.
- `head.py`: inventory, the head, analytic gradients, training, thresholds, metrics.
- `splits.py`: allocates whole template families (a family may span senses, as a cue-swapped
  minimal pair does) greedily under per-stratum counts, reports a failure to allocate if a stratum
  would lack a part (another assignment might exist), and refuses a
  plain, masked or tokenizer-masked sequence on two sides.
- `export_features.py`: one frozen BERT pass per sentence with the word masked; saves only the
  masked-slot states and the input lexical rows, with hashes, shapes and dtypes. `load` binds
  them to the ordered (text, target word) items, the inventory and its row order, and the
  revision.
- `run.py`: every arm on cached features, side by side.

## Running

```bash
python3 -m unittest tests.test_masked_sense_mapping -v        # NumPy; torch parts skip without it
python3 examples/masked_sense_mapping/export_features.py --tiny --out /tmp/msm.npz   # smoke test only
python3 examples/masked_sense_mapping/run.py --features /tmp/msm.npz
```

The pinned run (John's PC, CPU is enough; the model download is blocked in the cloud sessions):

```bash
python3 examples/masked_sense_mapping/export_features.py --model bert-base-uncased \
    --revision 86b5e0934494bd15c9632b12f734a8a67f723594 --out /tmp/msm_bert.npz
```

## Next

1. Widen the inventory: at least two frequent non-anchor words per tested concept besides the
   held-out rare sense, and an illness anchor declared before any run.
2. Write the fresh corpus, model-reviewed against the checklist, with a separate abstention set.
3. Lock the preregistration (proposal §3 and §4), then the pinned export and the run.

## Fresh corpus, draft v1 (`corpus_v2.py`)

Written Dec 24 on the inventory dot cleared: praise transfer is the primary claim (`sick`, `cool`,
`wicked`, `sweet`; held-out rare `sick/great`), `cool/chilly` is the second rare target with the cold
donors `chilly`, `frosty`, `icy`, illness (`rough`, `green`) is exploratory, and `can`, `fly` are POS
controls. Anchors declared before any run: praise → `awesome`, cold_temp → `cold`, illness → `ill`
(a known risk: it has a slang praise reading), aloof → `unfriendly`. 609 sentences in 200 families
(template × 3 fillers; three cue-swapped pairs share a family), plus 18 sentences meant to be
ambiguous for the abstention set. No sentence contains a second inventory word or anchor.

**Blind model review (v1, `review_v1.jsonl`).** Three fresh model sessions labelled every sentence's
reading (one of the two glosses in `REVIEW_GLOSS`, `both` or `neither`), naturalness and register,
without the intended sense or role. Model-reviewed, not human-checked. A family is kept only if every
sentence in its cell was read as intended and labelled natural `yes` (`support()`,
`surviving_items()`). 24 sentences failed (22 awkward, 2 read as both), so 555 sentences remain. Every
failing sentence was read with the intended sense or as both; none was read with the other sense.

| Word | Sense | Formal (kept/written) | Casual (kept/written) | Role |
|---|---|---|---|---|
| sick | ill | 5/7 | 6/6 | primary |
| sick | great | 0/0 | 10/11 | primary (rare target) |
| cool | chilly | 9/9 | 5/6 | primary (rare target) |
| cool | excellent | 2/2 | 8/9 | primary |
| wicked | evil | 10/10 | 3/3 | primary |
| wicked | great | 0/0 | 9/10 | primary |
| sweet | sugary | 7/9 | 6/6 | primary |
| sweet | great | 0/0 | 9/11 | primary |
| chilly | cold | 6/6 | 1/2 | cold_donor |
| chilly | unfriendly | 6/7 | 1/1 | cold_donor |
| frosty | cold | 6/7 | 1/1 | cold_donor |
| frosty | unfriendly | 7/7 | 1/1 | cold_donor |
| icy | cold | 7/7 | 1/1 | cold_donor |
| icy | unfriendly | 7/7 | 1/1 | cold_donor |
| rough | coarse | 5/7 | 1/1 | exploratory |
| rough | unwell | 3/3 | 3/5 | exploratory |
| green | colour | 6/6 | 2/2 | exploratory |
| green | nauseous | 4/4 | 3/4 | exploratory |
| can | container | 5/5 | 1/1 | pos_control |
| can | able | 5/5 | 1/1 | pos_control |
| fly | insect | 5/5 | 1/1 | pos_control |
| fly | travel_by_air | 5/5 | 1/1 | pos_control |

Register columns are the writer's labels; the reviewers disagreed on 14 sentences. Praise is casual
only for `sick`, `wicked` and `sweet` (formal praise is unnatural there), so register and sense are
crossed only for `cool/excellent` and the non-praise senses. Of the 18 ambiguous sentences, the
reviewers read only 8 as `both`; the abstention set needs rewriting before it is used. In the pair
`sick/pair/0` the praise variant failed and the illness variant survives, so that pair can't serve as a
crossed contrast.

Not yet done: the single-WordPiece preflight on John's PC for every word and anchor, per-word key
angles, the frozen evaluation manifest with the realized split and the k = 0/2/6 training IDs, and the
locked preregistration. No vectors have been computed on this corpus.

### Second blind pass and v2 additions (Dec 24)

**Second pass (`review_v1_gemini.jsonl`).** A model from another family (Gemini, run by John) labelled
the 441 primary and cold-donor sentences and the 18 ambiguous ones in the same blind setup (shuffled
ids, A/B gloss letters shuffled per word). Reading agrees with pass 1 on 438/441; Gemini never read
the other sense. It found 10 awkward sentences, most of them real errors. Families kept by both passes:
131 of 144; every primary sense keeps at least 9. Gemini calls 205 of the 234 writer-"formal" rows
neutral, so register is recoded from the blind labels as casual vs not_casual (`consensus()`), and
rows the passes split on are `disputed` and leave the within-register analysis only. Neutral is never
called formal. 8 ambiguous rows were read as both by both passes (`joint_ambiguous()`): a small gold
abstention set, not a rate estimate.

**Gate (dot):** primary and donor rows count only if every independent pass keeps the whole family
(the intersection). All original labels stay in the files; disputed readings stay out until
adjudicated. Model-reviewed, not human ground truth.

**v2 additions (`build_corpus_v2()`).** `cool/chilly/12` ("cool af, my hands are numb") is dropped
from the main corpus (`DROPPED_FAMILIES`). Failed v1 families get repairs under new `/v2/` family IDs
(never rescued into the v1 family), with new independent families where support was thin (casual
temperature and casual unfriendly for the cold donors, more praise families), five true matched frames
(same word, frame and register; only the sense-bearing clause changes), a cue-conflict challenge set
kept out of primary gold, and 18 more meant-ambiguous sentences. The old `MINIMAL_PAIRS` are grouped
contrasts, not matched pairs. One planned repair repeated a v1 template and was withdrawn
(`WITHDRAWN_V2`). Batch 2 (159 rows) is reviewed blind by a fresh Claude session
(`review_v2_claude.jsonl`: 37 of 39 families kept; the sweet and frosty matched frames were read as both
on one side) and is out to Gemini for the second pass.

**Preflight (`preflight.py`).** Single-WordPiece check for every inventory word, anchor and the
secondary anchor control, then alpha, plane status, halfway-key angle phi and the pairwise ceiling
from the frozen input rows only. Run before fitting and never used to rewrite the corpus.


**Tokenizer preflight, attempt 1 (Dec 24, John's PC).** bert-base-uncased @86b5e09 splits `frosty`
(frost ##y) and the aloof anchor `unfriendly` (un ##fr ##ien ##dly); every other word and anchor is
one piece. On dot's advice, on the tokenizer rule alone and before any fit: `frosty` leaves the locked
experiment (`TOKENIZER_EXCLUDED`; rows kept, scored nowhere, no replacement), and the aloof anchor is
withdrawn (`RETIRED_ANCHORS`): the unfriendly senses keep their ids and glosses and use the raw word
direction, with no aloof-transfer claim. Cold donors are now chilly and icy; the cold-transfer claim
stands only if both keep distinct, contrastive, rotatable training support after the family split and
k = 0 subsampling, and is reported untestable otherwise. The angles from attempt 1 are diagnostics,
not a reason to choose words. `preflight.py` now records the excluded pieces and flags identical-key
collisions (can and fly, whose senses have no anchor).

**Batch 2, second pass (`review_v2_gemini.jsonl`).** Gemini again, through its chat app this time.
Under the intersection gate, 23 of the 28 locked v2 families are kept (frosty excluded). Dropped: the
cool, sick and sweet matched frames (one side awkward or read as both; only the wicked frame survives),
one casual cool/chilly family ("the park got really cool after sunset" read as both) and one chilly/cold
repair ("went inside early" from a campsite or bus stop). The cue-conflict challenge set: the six
"cool ... shivering" and "cool af ... hot day" rows were read as temperature by both passes, the three
"vibes were chilly ... freezing" rows as both. Jointly ambiguous v2 rows: 7 of 18, 4 of them outside the
excluded frosty, so the gold abstention set is 12 (8 from v1, 4 from v2).

Combined locked support (families kept by both passes; v1 + v2): sick ill 12, sick great 10, cool
chilly 14, cool excellent 12, wicked evil 16, wicked great 13, sweet sugary 14, sweet great 13, chilly
cold 9, chilly unfriendly 9, icy cold 10, icy unfriendly 9; 141 families, 423 rows. These are
pre-split counts; the split and the k = 0/2/6 subsamples are frozen next.

### Freeze (Dec 24, `freeze.py`, `results/freeze_v2.json`)

Run once after the final preflight (`results/preflight_v2.json`, attempt 2: every remaining word and
anchor is one WordPiece; attempt 1 is kept as `preflight_v2_attempt1.json`). Seeds declared in the
script before it ran (split 20261224, k 20261225); no reroll. Locked rows are the families kept by both
passes of their batch; exploratory words and POS controls use single-pass survival for v1 rows. The
wicked matched frame is held out as a one-family descriptive diagnostic. Split by whole families over
(word, sense) strata; k = 0/2/6 is one condition per rare target (that target's training positives
removed, the other target whole), adding one row from each of 2 and 6 distinct training families,
nested. Validation and test are shared by every condition and arm. One common non-rare validation mask
(105 rows) selects checkpoints and fits thresholds everywhere; the 15 rare-labelled validation rows are
reported only, so k = 0 means zero positive optimizer exposure. Test (120 rows) is used whole. The 12
abstention rows and the 9 challenge rows stay out of fitting and thresholds. The freeze fails closed
unless the preflight is the pinned evidence run for the current inventory hash, all single WordPiece,
with complete geometry. `rows_sha256` digests the rows and picks; `locked_sha256` covers the whole
locked payload (seeds, review and preflight hashes, inventory, donor checks, stages).

At k = 0 both transfer claims are testable: sick/great has the praise donors cool, sweet and wicked
(each with training families on its other sense); cool/chilly has the cold donors chilly (5 families)
and icy (6), each contrasted by 5 unfriendly families. sick/great has exactly 6 training families, so
k = 6 uses all of them. The partition and picks are unchanged by the receipt fixes (dot, Dec 24); see
`results/freeze_v2.json` for the current `rows_sha256` and `locked_sha256`.

### Claim 3 ranking set (Dec 24, `ranking_v1.py`, `results/ranking_freeze_v1.json`)

72 made-up triplets, frozen before any runner or contextual vector: 24 rank triplets per rare target
(query with the rare sense, a meaning-preserving positive with a different inventory word, a natural
same-POS distractor with another word) and 12 same-candidate controls per target (positive and
distractor share one word in its two senses, so raw word vectors tie). No geometry anchor is a
candidate; no sentence reuses a corpus template or an exact or masked corpus text. Two blind passes
(a fresh Claude session, then Gemini) labelled each sentence's reading, naturalness and register and
which candidate is closer in meaning to the query, without the roles. The closer judgement agreed on
72/72. Intersection gate: 67 kept (sick/great 22 rank + 11 control, cool/chilly 22 rank + 12 control),
above dot's minimum of 16 surviving rank triplets per target. Dropped: cc15 and cc24 (awkward
distractors in both passes), sg06 and sg16 ("feel green", Gemini) and ks01 ("really cool, i'd bring a
jacket", Gemini). Registers are recorded per pass, not gated; for sick/great most distractors were
labelled neutral against casual queries. Claim 3's register criterion is amended before fitting (dot):
the broad semantic-ranking primary uses every kept rank triplet; the consensus register-matched subset
(all three sentences, both passes) is reported separately and backs a register-controlled claim only
with at least 16 independent groups. That holds for cool/chilly (17 groups) and not for sick/great
(6), so sick/great makes no register-controlled claim. Triplets sharing a scene resample together
(`SCENE_GROUPS`, assigned by hand before any vector): sick/great has 20 independent rank groups and
cool/chilly 22, both above 16. The gate needs exactly the two designated passes, each with one
complete record per triplet.


## Locked runner (Dec 24)

`locked_run.py` runs only the preregistered experiment (proposal §5) and refuses anything else.

- It recomputes `results/freeze_v2.json` and `results/ranking_freeze_v1.json` from source and refuses a payload that differs from that recomputation or from its own `locked_sha256`.
- For each condition (sick/great primary, cool/chilly secondary; k = 0, 2, 6) it fits on that condition's training rows. It selects the checkpoint and fits the abstention threshold on exactly the 105 locked selection rows, then evaluates on the fixed 120 test rows. Before fitting it asserts the rare-positive count per stage (k in training, 0 in selection) and that the k positives come from k families.
- Abstention, challenge, diagnostic and ranking sentences are only scored, never fitted on. `check_feature_isolation` also requires the tokenized masked-id sequences to be disjoint across parts.
- Claim 3 scores every locked triplet two ways: on the vectors each head emits, where an abstention or a tie is not a win, and on the oracle-routed gold-sense value. It reports rank, same-candidate control and the register-matched rank subset separately. The paired bootstrap (seed 20261227, 2,000 draws) resamples scene groups once per draw for both arms and carries all of a group's triplets.

After dot's first review (Dec 24) the runner also: accepts only the pinned model, resolved commit and last layer, and checks lexical and initial angles against the frozen preflight; refuses zero or nonfinite vectors and writes JSON with `allow_nan=False`; refuses a tokenized ranking context repeated across scene groups; scores the rare-validation, abstention, challenge and diagnostic rows as report-only; reports per-sense test scores and the primary-only macro, threshold policy, stage families, parameters, ceilings, angles and selected epoch; adds matched triplet coverage; keeps every triplet's outcome; fits the anchor endpoint and scores lexical and masked-state cosine baselines; and uses the locked settings in proposal §5 (10,000 bootstrap draws).

Synthetic tests: `python3 -m unittest tests.test_masked_sense_locked_run -v`. The tiny-BERT export test runs where torch is installed (CI).

Real run, on the PC, CPU only, after review:

```
python3 examples/masked_sense_mapping/export_features.py --locked --revision 86b5e0934494bd15c9632b12f734a8a67f723594 --out /tmp/locked_features.npz
python3 examples/masked_sense_mapping/locked_run.py --features /tmp/locked_features.npz --out examples/masked_sense_mapping/results/locked_run_v1.json
```

## Post-hoc angle readout on locked run v1 (Dec 24, not preregistered)

Locked run v1 (`results/locked_run_v1.json`) did not support the primary: learned beat halfway on one of 22 sick/great rank triplets, 95% CI [0.00, 0.15]. Every arm and the masked-state baseline sit near the ceiling. Following John's idea, as dot refined it, `posthoc_angles.py` adds graded angle readouts. They never change the v1 result or its decision, and nothing is tuned on them.

- It refits each head with the locked settings and refuses unless the refit reproduces the v1 receipt: selected epoch, threshold and every emitted triplet outcome.
- **Sense rows:** angle from the continuous query q = unit(Wh+b) to the gold centroid, the signed margin over the nearest rival, the centroid separation and margin / separation. Three centroids are reported apart: a priori sense values, the unit mean query of that stage's training rows, and, independent of any head, the unit mean training masked state. An empirical centroid with no training rows (the rare target at k = 0) is unavailable.
- **Triplets:** margin angle(q, d) − angle(q, p) in degrees, on continuous queries, unthresholded top-sense values, oracle values and the two baselines. Learned − halfway mean margin is bootstrapped by scene group with shared draws.

```
python3 examples/masked_sense_mapping/posthoc_angles.py --features /tmp/masked_sense_locked_features.npz --out examples/masked_sense_mapping/results/posthoc_angles_v1.json
```

## Version 2: crossed contexts (Dec 24)

The frozen sets are `crossed_v4.py` (48 2×2 families) and `results/crossed_freeze_v4.json`. The plan and the locked decisions are in proposal §6. `crossed_run.py` refits every head exactly as in v1, and refuses unless each refit reproduces the v1 receipt. It then scores the crossed sentences:

- normalised continuous-query margins against a priori values (tied arms), actual keys (untied arms) and training-only empirical centroids;
- top-1, coverage, and pair reversal;
- learned − halfway paired by family, with a 5° separation floor;
- quad triplet margins on queries, unthresholded and oracle values, and two head-free baselines.

Only the CLI path, after the pinned-model and isolation checks, sets `evidence`.

```
python3 examples/masked_sense_mapping/export_features.py --crossed --revision 86b5e0934494bd15c9632b12f734a8a67f723594 --out /tmp/masked_sense_crossed_features.npz
python3 examples/masked_sense_mapping/crossed_run.py --features /tmp/masked_sense_locked_features.npz --crossed-features /tmp/masked_sense_crossed_features.npz --out examples/masked_sense_mapping/results/crossed_run_v1.json
```
