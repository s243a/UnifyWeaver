# Masked-context mapping to a priori word-sense embeddings

**Proposal for UnifyWeaver · Draft, not implemented or evaluated**

**Recommendation:** Train a small mapper to read BERT’s contextual state at the `[MASK]` position and choose among the declared senses of the actual word. Construct each candidate sense vector by turning the base word vector toward its concept anchor. Start with a fixed halfway rotation and compare it with one learned signed angle per concept, as in #4578. Retain the simpler version unless the learned rotations improve performance on genuinely fresh examples.

Consider “The game was [MASK], and the crowd went wild.” The system knows that the missing word was *sick*, but does not know its sense. It must distinguish `sick/great` from `sick/ill`, return the evidence for each and, if justified, emit the `sick/great` vector. “She felt [MASK] and stayed home” can produce a different vector for the **same** word. “That was [MASK]” need not produce a confident decision.

## Why the two experiments belong together

The [observed-sense experiment (#4579)](https://github.com/s243a/UnifyWeaver/blob/1558785/examples/observed_word_sense/README.md) found that the masked token state alone recovered sense labels remarkably well on its synthetic corpus: macro clustering ARI 1.00 and held-out nearest-centroid accuracy 99.4%. The midpoint of the masked and unmasked token states scored 0.9875 ARI and 98.9% accuracy. The sentence-pooled primary passed its clustering and classification gates, but missed joint concept alignment. These results do not establish that BERT independently identified the missing word or that the midpoint is better than both endpoints.

The [a priori experiment (#4578)](https://github.com/s243a/UnifyWeaver/blob/1558785/examples/wam_circuit_grammar_register/SENSE_EMBEDDINGS.md) supplied named word senses, shared concepts and a construction for a selected sense vector. Its learned rotation did not beat the word-only arm on the predeclared rare-sense test. In particular, when *cold* was its own anchor and rare `cool/chilly` had zero positive examples, the temperature angle had no direct positive non-anchor example. A fixed halfway turn can supply a candidate even in that case. Whether it supplies a useful candidate is the question.

**The two midpoints are different.** #4579 used two observations of the same sentence (word masked and word present). Here the midpoint is between the lexical word vector and a declared concept anchor. The context chooses a target; it is not one of the endpoints of the target. Only one masked BERT pass is needed at inference for a single target word.

## 1. Construct the a priori targets

Keep word-specific IDs separate from shared concepts. `sick/great` and `cool/excellent` can both map to `praise` without being the same lexical sense. Retain `praise → awesome` and `cold_temp → cold`. Do not choose an illness anchor after inspecting test results. The existing unanchored `sick/ill` uses the base vector; disclose this asymmetry. In a subsequent balanced experiment, declare all anchors before seeing results.

Choose one frozen lexical table E before training. A reproducible first choice is the input word-embedding table of the pinned `bert-base-uncased` checkpoint for the one-WordPiece vocabulary in this experiment. Use the same table for both word and anchor. This is a new target space, not an assertion that #4578’s trained vectors and BERT’s contextual states have comparable coordinates. Test the declared geometry rather than assuming a vocabulary embedding for *cold* is a pure temperature concept.

Let u be the normalized base vector and v the normalized anchor vector. Their angular separation is α. The unit component of v perpendicular to u is p.

$$
u=\frac{E[w]}{\|E[w]\|},\qquad v=\frac{E[a_c]}{\|E[a_c]\|}
$$

$$
\alpha=\arccos(\operatorname{clip}(u^\top v,-1,1)),\qquad p=\frac{v-(u^\top v)u}{\|v-(u^\top v)u\|}
$$

For nondegenerate pairs, rotate in the plane of the base and anchor:

$$
t_{w,s}(\theta)=\cos(\theta)u+\sin(\theta)p
$$

### A. Fixed halfway rotation

$$
\theta=\alpha/2,\qquad t_{w,s}=\frac{u+v}{\|u+v\|}
$$

The shorter-arc midpoint needs no fitted angle. It can give a new or rare sense a useful starting vector immediately, provided the anchor is meaningful. Different words sharing a concept generally have different angles and remain distinguishable.

### B. Learned rotation

$$
\theta=\theta_c,\qquad -\pi/2\leq\theta_c\leq\pi/2
$$

One shared signed angle per anchored concept reproduces #4578’s economical idea. A negative angle turns away; a learned angle can also overshoot the anchor. It costs one additional scalar per concept but needs adequate training signals. As an optional separate ablation, learn a fraction of the base-to-anchor angle, θ = f_c α, with f_c restricted to [0,1]. That keeps the representation on the shorter arc and includes the fixed midpoint at f_c = 0.5.

### C. Endpoint controls

Zero rotation is the word-only direction: it preserves the lexical identity but cannot distinguish senses by geometry alone. Full rotation to the anchor discards distinctions among different words with the same anchor. These are useful controls, not proposed defaults.

Use unit directions for scoring; multiply by the norm of E[w] if a consumer needs a norm-preserving output. Missing anchor, plain sense or self-anchor returns the base direction with an explicit reason. For near-parallel pairs, use a stable identity fallback. An antipodal pair has no unique shorter-arc midpoint; flag it and do not present the identity fallback as a valid midpoint. Refuse zero or nonfinite base vectors and flag invalid anchor vectors. Log angular separations and prototype collisions. If two senses have indistinguishable targets, the geometric head cannot disambiguate them; dictionary order is not evidence.

## 2. Capture the masked-context inference

Replace the single marked word with `[MASK]`, keeping its position. With BERT frozen, take the last-layer hidden state h at the masked slot, rather than averaging the sentence. Fit a shared projection from the contextual space into the lexical target space:

$$
q=\frac{Wh+b}{\|Wh+b\|}
$$

The simplest conditioning on the known word w is to restrict the softmax to its declared inventory S(w). Temperature τ is positive and controls the sharpness of the distribution; a zero or nonfinite projected vector is refused:

$$
P(s\mid x_{\mathrm{masked}},w)=\frac{\exp(q^\top t_{w,s}/\tau)}{\sum_{r\in S(w)}\exp(q^\top t_{w,r}/\tau)}
$$

Consequently the same masked context can rank different candidates for *sick* and *cool*.

### The mapper is one attention head

Read this way, the masked sentence is a training example of the context in which a sense should be gated on. The projected masked state q is the **query**; the known word's candidate sense vectors are the **keys**; the softmax over S(w) gives the gate weights. Sense detection (the gate) and sense representation (the values) are separate parts, so the gate can be improved without relearning the vectors, and it can abstain.

- **Tied, primary.** Keys = values = t_{w,s}, key size = D. The selected vector is the value of the chosen key, or an abstention. The attention-weighted value Σ_s P(s) t_{w,s} is the soft output and stays exploratory, as below.
- **Untied, controls.** Values stay t_{w,s}, fixed and identical across these arms, so only routing changes. (a) A learned key per word sense; (b) one learned key per concept, shared across words (the shared *praise* gate: does what *cool/excellent* and *awesome* teach route a rare *sick/great*?). Plain senses and senses without a concept keep their own key. Compare (a) and (b) first at key size D, so sharing is tested without untying and compression changing together; then 32 and 64 as a compression ablation. Untied keys are unit-normalized like the query, so a learned key norm cannot buy confidence. Report effective and stored parameters separately.
- Senses keep separate IDs even when they share a concept or a target. If two keys of one word collide, the head reports the collision and does not make an arbitrary confident choice. Do not feed the gold register, concept, sense label, unmasked target state or grammar verdict into the mapper. Register cues naturally present in the sentence remain legitimate evidence and a possible shortcut to test. If there is not enough context to choose confidently, preserve the alternatives.

```mermaid
flowchart TD
    A[Sentence with target masked] --> B[Frozen BERT masked-token state]
    B --> C[Learned projection]
    D[Known word and declared senses] --> E[Base word and concept anchors]
    E --> F[Halfway or learned rotation]
    C --> G[Score candidate sense vectors]
    F --> G
    G --> H[Sense distribution]
    H --> I[Selected vector or abstention]
```

Train W and b by cross-entropy on independently annotated sense labels. First train against fixed targets. Then fit the projection and concept angles jointly in the learned arm with frozen base and anchor vectors, keeping the decoder class, tuning budget, splits and stopping rule identical.

Do not start the learned arm at a degenerate zero rotation that makes every sense of a word coincide. Preregister a nonzero initialization using only lexical geometry (for example, half the average training-inventory separation for each concept), or a staged warm start. Report effective training counts, angle gradients and initial/final angles by concept. A concept without a direct positive non-anchor example must be labeled accordingly. Do not train unconstrained targets and then call agreement with moving targets proof of semantic alignment.

Return the distribution, selected sense ID (if any), vector and confidence. Set the abstention thresholds on validation data only. Closed-set softmax confidence is not a reliable detector of novel meanings, and a one-sense inventory is not proof of that sense. Test ambiguity and out-of-inventory uses separately. An unresolved case should retain alternatives or fall back explicitly to the base word; a probability-weighted vector may be an exploratory soft representation, but it is not a selected sense.

## 3. Test three different claims

Build a new corpus, model-reviewed: a second, independent model checks every sentence against a written checklist (natural usage, intended sense, register, ambiguity, cue leakage, family grouping), and John reviews only the disputed cases if human validation is wanted. Call it model-reviewed, not human-checked. Genuinely ambiguous sentences go to a separate abstention set rather than receiving forced gold labels. Widen the inventory first: at least two frequent non-anchor words per tested concept besides the held-out rare sense, and an illness anchor declared before any run; check that each is one WordPiece and that the usage is genuine, not just listed under the concept. The current inventory stays as a compatibility and low-support fixture. Cross sense with register where natural, including casual illness and praise without slang markers. Balance the valid cells. Document cells that would require unnatural language rather than manufacturing balance. Separate train, validation and locked test by template family, not individual substitutions. Plain and masked texts must be disjoint; group paraphrases and cue-swapped minimal pairs together. The old #4579 corpus is a compatibility check only. POS controls such as *can* and *fly* must not carry the primary same-POS sense score.

### Claim 1: Did we capture information inferred from context?

Compare projected fixed and learned targets with word-prior, masked-state nearest centroids, an ordinary sense-label classifier on the same masked state, shuffled context, and a register-only control. Use the ordinary unmasked token as a separate readout control, not as mapper input. Report per-word and macro accuracy, log loss, calibration and accuracy versus answered coverage. If a plain classifier wins, the contextual evidence is real but the geometric target is not the best decoder.

### Claim 2: Does anchoring help a rare lexical sense?

Give each designated rare word-sense pair 0, 2 or 6 positive training examples while keeping other senses and the held-out set matched. Count the actual gold targets. At zero, the sense and anchor map remain known, and the sense may receive negative gradients. Train on frequent non-anchor words of each supported concept, and include a low-support condition that exposes the previous asymmetry. Compare halfway, learned, anchor-only, shared concept delta and an equal-size shuffled anchor map. A zero-positive per-sense centroid is unavailable, not a zero vector; state its fallback. Separate results for each rare sense so that a successful praise arm cannot hide a failed temperature arm.

### Claim 3: Are the emitted vectors useful independently of the sense label?

Give an evaluator only the output vector, not the masked state, register or sense ID. On fresh, annotated sentence pairs containing different target words, rank a meaning-preserving paraphrase above a same-POS, register-matched distractor. Withhold test word pairs and paraphrase families from fitting. Include related concepts beyond exact inventory matches and do not define correctness by nearest anchor. Compare the raw word vector, masked state directly, ordinary sense classification followed by the same prototype lookup, and oracle-sense lookup. Also compare the untied routing arms with identical values. This separates a routing error from an unhelpful target vector, so better detection cannot pass for better embeddings. Retrieving the anchor used to construct the vector is not independent validation.

**Decision rule to lock before the run:** make rare-sense transfer at two positive examples the primary learned-versus-halfway comparison on the independent pair-ranking task. Report zero and six separately. Use paired intervals resampling independent held-out families rather than individual fillers or repeated optimizer seeds as though independent. If learned angles show no clear improvement, retain halfway for simplicity only if the anchored bridge itself adds useful performance over the declared controls. Otherwise keep the masked-state classifier and report the negative geometry result. A high synthetic score is not a deployment guarantee.

## 4. First implementation slice

Start with a CPU-testable prototype, frozen representations and cached masked states. The pinned-model run is a forward pass over about a thousand made-up sentences, so it runs on the CPU of John's PC, which is needed only because the model download is blocked in the cloud sessions; no GPU run is planned.

1. `examples/masked_sense_mapping/geometry.py`: halfway, learned θ_c, fractional f_c and endpoint targets, with the fallbacks and refusals above returning reasons. `head.py`: the tied and untied heads, inventory-restricted softmax, the preregistered nonzero angle initialization and validation-only abstention thresholds, returning the distribution, sense ID or none, vector, confidence and reason. NumPy only, trained on cached features, so it runs in any CPU session.
2. `export_features.py` (torch, transformers): the masked-slot states and the frozen input lexical rows for the vocabulary, with hashes and shape and dtype checks, nothing else. A tiny random-weight BERT exercises it in CI; that is a smoke test, not evidence of sense detection.
3. The widened inventory, the model-reviewed corpus and the locked preregistration, reviewed before any real run. Record the BERT revision `86b5e0934494bd15c9632b12f734a8a67f723594`, corpus and lexical-map hashes, splits, angle initialization, thresholds, training counts and complete result table. Unit-test midpoint equidistance, norm preservation, rotation sign, fallback/refusal cases, ambiguous outputs, absence of gold-label inputs and family-level separation. Check every analytic gradient (projection, temperature, angles, untied keys) against finite differences, including θ = 0 with nondegenerate anchors. Test exact ties and collisions, one-sense inventories, and that the selected output stays distinct from the weighted mixture: an abstention never emits a selected sense. Report unconditional top-1 beside matched-coverage accuracy, and log each word's pairwise confidence ceiling: for two unit keys φ apart the largest logit gap any query can reach is 2 sin(φ/2)/τ (at τ = 0.1 and φ = 10°, binary confidence cannot pass 85.1%), so wider learned rotations can raise coverage without better detection. For larger inventories the pairwise bound is an upper bound, not an attainable multiclass confidence. Define abstention coverage and its scoring on the independent pair-ranking task before any result, and hold routing and evaluation pairs fixed for geometry-only comparisons. No new GPU compiler operator or exact-arithmetic claim is necessary: projection, normalization and rotation are real-valued.

**The deliverable is not another cluster plot.** It is a traceable answer to what the context implied, which declared sense captured it, and whether the resulting compact sense vector helps with a task that the masked state or sense label alone could not.

## 5. Locked preregistration (Dec 24)

Locked at `examples/masked_sense_mapping/results/freeze_v2.json` (`locked_sha256` 8eaf1a6d61b7…, `rows_sha256` 98255db6944c…), reviewed by dot. No more corpus changes. Nothing has been fitted on this corpus.

**Model and preflight.** bert-base-uncased at revision `86b5e0934494bd15c9632b12f734a8a67f723594`, frozen. `results/preflight_v2.json` (attempt 2; attempt 1 kept as `preflight_v2_attempt1.json`): every scored word and anchor is one WordPiece. On the tokenizer rule alone, before any fit, `frosty` left the experiment (rows kept, scored nowhere, no replacement) and the aloof anchor `unfriendly` was withdrawn (the unfriendly senses use the raw word direction; no aloof-transfer claim). Anchors: praise → *awesome*, cold_temp → *cold*, illness → *ill* (a known risk: it has a slang praise reading). Preregistered learned-angle initialisation, half the concept's mean α from the input rows: praise 32.363°, cold_temp 28.739°, illness 35.008°. *can* and *fly* have identical keys by construction and stay outside every primary macro.

**Corpus.** `corpus_v2.py`, made-up sentences, model-reviewed and not human-checked: two independent blind passes from different model families on every primary and cold-donor row (Claude subagents, then Gemini). A family counts only if both passes read every one of its sentences with the intended sense and as natural (the intersection). All labels stay in `review_*.jsonl`; disputed readings are out until adjudicated. Register is recoded from the blind labels as casual vs not_casual; disputed-register rows leave only the within-register analysis. Locked support: 141 primary and donor families (sick ill 12, sick great 10, cool chilly 14, cool excellent 12, wicked evil 16, wicked great 13, sweet sugary 14, sweet great 13, chilly cold 9, chilly unfriendly 9, icy cold 10, icy unfriendly 9). Praise is casual-only for sick, wicked and sweet, and cool/excellent has two not-casual families, so no formal-register claim is made. The surviving wicked matched frame is a one-family descriptive diagnostic, held out of train, validation and test; it cannot establish register-independent sense detection for every word.

**Split and conditions.** Whole families over (word, sense) strata, seed 20261224, never rerolled. Two rare-target conditions, reported separately: **sick/great is primary**, **cool/chilly is secondary**. Each is its own condition, not simultaneous zero-shot transfer for both senses: the target's training positives are removed at k = 0 and the other target stays whole. k = 2 and k = 6 add one row from each of 2 and 6 distinct training families, nested, seed 20261225; sick/great has exactly 6 training families, so k = 6 uses all of them. At k = 0 sick/great has three contrasted, rotatable praise donors (cool, sweet, wicked) and cool/chilly has two cold donors (chilly with 5 families, icy with 6, each contrasted by 5 unfriendly families). If a donor check fails on a later run, that claim is reported untestable, not rescued.

**Selection and calibration.** One common non-rare validation mask (105 rows) selects checkpoints and fits abstention thresholds in both conditions, at every k and for every arm. The 15 rare-labelled validation rows are reported only, so k = 0 means no positive label for its target in the optimizer, checkpoint selection or calibration, while target-key negatives and the lexical anchors stay. Test (120 rows) is fixed and used whole. The 12 rows both passes read as ambiguous form the abstention set and the 9 cue-conflict rows the challenge set; neither enters fitting or thresholds.

**Runner requirements before any real sweep (dot).** Recompute and verify `locked_sha256` from the loaded payload rather than trusting the stored value; enforce the exact selection mask for both fitting and thresholds; record actual per-stage rare-positive counts; keep fixed test rows, predeclared denominators and matched-coverage comparisons; check tokenized masked-id disjointness across every part at feature export. **Claim 3 ranking set.** Frozen at `results/ranking_freeze_v1.json` before any runner or contextual vector: 22 rank triplets and 11 same-candidate controls for sick/great, 22 and 12 for cool/chilly, kept by both blind passes from 72 written (minimum 16 rank triplets per target). Primary: strict correct wins over all locked sick/great rank triplets at k = 2, learned vs halfway; ties and abstentions are not wins; ties, answered coverage, conditional accuracy and matched-coverage curves are reported beside it, with a paired bootstrap by scene group (20 independent rank groups for sick/great, 22 for cool/chilly). Claim 3's register-matched distractor criterion is amended before fitting: the broad primary uses every kept rank triplet, and the consensus register-matched subset is reported separately, backing a register-controlled claim only with at least 16 independent groups (cool/chilly 17; sick/great 6, so no register-controlled claim for sick/great). Unmatched results are never presented as register-independent. Geometry-only comparisons use the same triplets with oracle routing; emitted routing is compared separately against the identical-value and oracle controls.

**Locked run settings (before any data, `locked_run.LOCKED`).** Optimizer seed 0, 300 full-batch Adam epochs at learning rate 0.05, temperature τ = 0.1 fixed, untied key size D, best selection-loss epoch kept. Abstention threshold: the lowest confidence whose answered selection accuracy reaches 0.95 with at least 10 rows from at least 3 families, fitted on the 105 selection rows only; otherwise none is reached and the head abstains. Matched coverage at 0.5 and 0.8 for classification and for triplets, where a triplet's confidence is the minimum of its three resolved predictions and a tie at the cutoff enters as a group. Paired group bootstrap: 10,000 draws, seed 20261227. **Decision rule:** the primary (sick/great, k = 2, learned − halfway, strict wins on emitted vectors over every locked rank triplet) is supported only if the 95% bootstrap lower bound is above 0. k = 0, k = 6 and cool/chilly are reported separately and never pooled into it. The real run accepts only the pinned model, its resolved commit and the last layer, checks the exported lexical angles and initial angles against the frozen preflight to 0.01°, and refuses zero or nonfinite vectors. Tiny-BERT and synthetic runs are tests, never evidence.

**Controls in this run.** Fitted heads: raw word direction and anchor endpoint (§1 C), halfway, learned, the ordinary label decoder (one learned key per sense with the same fixed values, `untied_sense`) and the shared concept key (`untied_concept`). Unfitted ranking baselines: raw lexical cosine of the three target words and direct cosine of the three masked states. Every comparison is learned minus that arm on the same triplets and the same bootstrap draws; only learned − halfway is the decision. The remaining §3 controls (a label decoder with its own learned values, the fractional angle, and smaller untied keys) are deferred to later runs, so this run makes no broader anchored-bridge claim than learned versus these.

## 6. Version 2 plan: crossed contexts (draft, not yet locked)

**Why.** Locked run v1 (`results/locked_run_v1.json`, #4598) did not support the primary: learned beat halfway on one of 22 sick/great rank triplets, 95% CI [0.00, 0.15]. Both tests sat at a ceiling. Every fitted head got sick/great right on every test row even at k = 0, and on the rank set the head-free masked-state cosine won 21 of 22, as did halfway. The post-hoc angle readout (`results/posthoc_angles_v1.json`, not preregistered) found learned's large emitted and oracle margin gains (+25° to +41°) track the wider separation its learned angle gives the senses (praise 32° → 71°). On the continuous query the difference was within noise (sick/great +3.1° [−1.5, 8.4]), and normalised by that separation halfway came out slightly ahead (0.77 vs 0.64 on test rows). V1 and its post-hoc readout stay as they are. Version 2 is a new preregistration.

**What changes.** Training, validation, selection, thresholds and the arms stay exactly as locked in §5, fitted on the frozen corpus_v2 splits. Only the evaluation sets and the primary metric are new.

1. **Crossed sense pairs (sense detection).** Each family is two natural sentences with the same target word, the same topic and the same register, where one disambiguating cue reverses the sense ("the waves were sick, best surf all year" against "the waves made me sick, I spent the trip at the rail"). Word identity, topic and register cannot separate the two senses, so only the cue can.
2. **Crossed ranking quads (value geometry).** Query q and positive p use the same word in the same sense with different topics. Distractor d uses the same word in the other sense with q's topic and register. Lexical cosine ties by construction (one word), and topic pulls the masked-state cosine toward d, so a win needs the sense.
3. **Mirror families** with the query in the common sense (sick/ill, cool/excellent) as a control, reported apart.

**Primary (sense-detection geometry).** For every row of a crossed pair: the continuous query q = unit(Wh+b), its normalised margin (angle(q, c_rival) − angle(q, c_gold)) / angle(c_gold, c_rival) against the a priori sense values, compared within the query's own space. Primary contrast: sick/great at k = 2, learned − halfway mean normalised margin over rare-target rows, paired by family, scene-group bootstrap (10,000 draws). Supported only if the 95% lower bound is above 0. A centroid separation below a predeclared floor (to be set before data, e.g. 5°) is reported as a collision and excluded, never divided through. Raw degrees, separation, top-1, coverage and the empirical (training-only) centroid readouts are reported beside it. cool/chilly, k = 0 and k = 6 are separate.

**Secondary (value geometry).** The paired angular triplet margin angle(q, d) − angle(q, p) on crossed quads, learned − halfway, with oracle and predicted (unthresholded) routing apart, strict wins and coverage beside it.

**Sizes and review.** Target at least 24 crossed families per rare sense (sick/great, cool/chilly), with at least 16 surviving both blind passes, the same for mirror families, and 24 crossed quads per rare sense. Two blind reviews from different model families (Claude, then Gemini) with the intersection gate used for corpus_v2. Every crossed sentence must be new text: no corpus_v2 or ranking_v1 sentence, no template reuse, no shared masked context.

**No mining.** The sets are written to the design above, not selected on any model's scores. A small separate development pool may be scored only to check that the pipeline runs and the design is not trivially solved. Test families are written and frozen before anything is scored on them, and no test family is chosen, edited or dropped on model output.

**Crossed set frozen (Dec 24).** `crossed_v4.py` (48 2×2 families, 192 sentences) after three register revisions (v1–v3 kept with their blind reviews as an audit; revisions stopped at v4 per dot because masked-context register labels flipped between fresh passes on unchanged text). Frozen at `results/crossed_freeze_v4.json` (`crossed_freeze.py`). Two blind passes from different model families: fresh Claude subagents, and Gemini 4 Neon (full sentences in the Gemini app, masked contexts in Perplexity). Gate per family: every one of the four sentences is read as intended and natural by both passes, and both passes see one binary context register (casual vs not_casual, target masked) across all four cells and agree on it. Families where the passes each see one register but disagree are a disputed sensitivity set. Result: sick 23 reading-pass families, 15 register-matched; cool 21 reading-pass, 17 register-matched; none disputed. With fewer than 16 matched families, the register-controlled sick test is untestable for v4. The register-controlled cool test is testable. All reading-pass results without register matching are reported descriptively. No model score was used to write, revise or select any family.

**Locked v2 decisions (dot, Dec 24).** The sick/great register-controlled primary is *untestable*, not failed: no confirmatory decision is made for sick in v2. The sick/great k = 2 learned − halfway normalised-margin estimate and its paired interval are reported descriptively on the 23 reading-pass families, with the 15 register-matched families shown separately. cool/chilly k = 2 stays the predeclared secondary, on its 17 register-matched families, with the same metric and interval. It can give register-controlled evidence, but it is not promoted to the primary. Other k values, the mirrors, and the crossed-quad value geometry (a routing-invariance challenge: identical word and sense give identical hard-emitted values) are descriptive.

### Related work

- [#4578: A priori sense embeddings](https://github.com/s243a/UnifyWeaver/pull/4578)
- [#4579: Observed word-sense embeddings](https://github.com/s243a/UnifyWeaver/pull/4579)


## 7. Version 2 result: crossed run v1 (Dec 24)

**Locked conclusion.** The sick/great register-controlled primary is **untestable**: only 15 families were matched, and the rule needed 16. The cool/chilly secondary (k = 2, 17 matched families, normalised continuous-query margin against a priori values) is **not supported**. Its estimated effect runs opposite to the prediction: learned − halfway = **−0.159**, 95% family-bootstrap CI [−0.188, −0.127], 17 of 17 families, none missing. No result below replaces this decision, and nothing was retuned.

**Receipt.**
- Run: `results/crossed_run_v1.json`, at runner commit `8666ce1`, CI 16/16 green, result commit `65ba161`. CPU on John's PC, `evidence: true`.
- Model: `bert-base-uncased` at `86b5e0934494bd15c9632b12f734a8a67f723594`, last layer, vocab sha `a240c9ab…`, E sha `d2f060e9…`, used by both exports.
- v1 export: H `394d54fc…`, items `32392d16…`, locked freeze `8eaf1a6d…`, ranking `7b89b9c2…`. Every v1 arm refit reproduced the v1 receipt.
- Crossed export: H `7dfdbd28…`, items `75fd69e1…`, crossed freeze `ad1d5184…`. No crossed context repeats a v1 context.
- Bootstrap: over families, 10,000 draws, seed 20261227.

**Two geometries.** The normalised margin is a *relative* angular score: margin ÷ the angle between the two sense centroids. It is not a measure of absolute closeness to the gold sense. Results are reported separately against the a priori values and against unit-mean training queries. The training-query centroids are unavailable at k = 0, which has no rare training rows.

Matched set, k = 2, halfway → learned:

| | rare raw margin | rare normalised | common normalised | separation | same-family reversal |
|---|---|---|---|---|---|
| cool, a priori | 19.7° → 27.3° | 0.50 → 0.34 | 0.61 → 0.54 | 39.1° → 79.1° | 30/34 → 29/34 |
| cool, training queries | 69.8° → 60.1° | 0.53 → 0.58 | 0.51 → 0.51 | 130.7° → 104.3° | 29/34 → 29/34 |
| sick, a priori | 26.0° → 43.5° | 0.66 → 0.59 | 0.68 → 0.72 | 39.6° → 74.2° | 30/30 → 30/30 |
| sick, training queries | 90.3° → 101.1° | 0.67 → 0.77 | 0.52 → 0.52 | 134.4° → 130.5° | 30/30 → 28/30 |

Learned − halfway on the normalised margin, matched sets (training-query comparisons are descriptive):

| | k = 0 | k = 2 | k = 6 |
|---|---|---|---|
| cool, a priori | −0.240 [−0.272, −0.206] | **−0.159 [−0.188, −0.127]** | −0.146 [−0.176, −0.114] |
| cool, training queries | unavailable | +0.041 [0.026, 0.061] | +0.008 [−0.010, 0.027] |
| sick, a priori (descriptive) | −0.104 [−0.129, −0.075] | −0.070 [−0.093, −0.042] | −0.015 [−0.039, 0.015] |
| sick, training queries | unavailable | +0.102 [0.083, 0.126] | +0.091 [0.069, 0.118] |

The reading-pass sets (21 cool and 23 sick families) give the same signs.

**Reading.**
- Against the a priori values, learned's raw margin rises while its normalised margin falls, because its denominator roughly doubles. That is consistent with a separation effect. It does not prove that the wider separation alone caused the change.
- Against training-derived centroids, learned queries separate the clusters slightly better at k = 2. This is a complementary geometry, not a replacement decision.
- Top-1 on the rare rows is the same for both arms: cool 0.88, sick 1.00.

**Baseline.** The head-free raw masked state against its own training centroids gives normalised rare margins of 0.09 (cool) and 0.22 (sick), with reversal 26/34 and 29/30. On cool quads (main direction, matched families), the strict win rate is 0.82 for learned, 0.76 for halfway and 0.41 for the raw masked state. On this set the fitted heads capture sense beyond topic. This is encouraging, but it is not a general transfer claim.
