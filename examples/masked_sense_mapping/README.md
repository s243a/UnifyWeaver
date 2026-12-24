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
