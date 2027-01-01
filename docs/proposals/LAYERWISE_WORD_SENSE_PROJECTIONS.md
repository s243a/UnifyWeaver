# Layer-wise word–sense projections in frozen BERT

**Theory and experimental design for UnifyWeaver · Reviewed by dot · Part A is finished work · Part B: the dictionary check has run, the code is drafted ([#4606](https://github.com/s243a/UnifyWeaver/pull/4606)) and it reproduces Part A's locked run v1; a development pilot has read all 13 layers on the old sentences; a development pool of 384 new sentences is written, 108 of its 128 families passed two blind reviews, and they have been run through BERT once, for development only; the locked test's 48 families are written, reviewed and picked, its rules and code were pinned (D8), and it ran once on Dec 27: H1 is supported (D9)**

**Question.** BERT turns a word into a different vector at every layer. Can one fixed dictionary of word–sense vectors, built from BERT's own word embeddings, be read from *every* hidden layer through a small projection per layer? If so, at what depth can we recover which word it is, which sense it has, and both together?

**Recommendation.** Freeze BERT. Build one word–sense dictionary and share it across all layers. Train one affine projection per layer. Compare training on a mixture of intact and masked sentences with training on intact sentences only. Score word identity, sense given the word, the two together, and angles, each on its own. Start with the fixed halfway dictionary, because its vectors do not move during training.

**How to read the claims.** Each claim carries one of four tags:

| Tag | Meaning |
|---|---|
| **[ours]** | Measured in our finished runs, with a committed receipt |
| **[lit]** | Reported in a cited paper, not re-tested here |
| **[math]** | Follows from the definitions |
| **[hyp]** | A prediction that this design would test |

Results are from draft [#4600](https://github.com/s243a/UnifyWeaver/pull/4600) and the drafts it is stacked on. The full protocol, receipts and result tables stay in [`MASKED_CONTEXT_SENSE_MAPPING.md`](https://github.com/s243a/UnifyWeaver/blob/a738e3142e128a08c76b148803c5f4f0214ae1b6/docs/proposals/MASKED_CONTEXT_SENSE_MAPPING.md) (§5–§7 there); this page only summarises them.

---

# Part A. What we did and what we found

## A1. Three vectors that are easy to confuse

| Vector | What it is | Role so far |
|---|---|---|
| **Word embedding** *u* | BERT's input-table row for the word (*sick*), before any sentence is read, scaled to length 1 | Start of the rotation |
| **Concept anchor** *v* | The same kind of row for one declared word per concept: praise → *awesome*, cold temperature → *cold*, illness → *ill* | Direction of the rotation |
| **Contextual state** *h* | The hidden state at the target's position after BERT has read a sentence | Projected to make the query |

A **contextual sense centroid**, the average of many states *h* (or of their projections) for one sense, is a fourth object. We have used it only as a second reference point when measuring. We have never rotated toward it (B8).

## A2. Building a sense vector

Let *α* be the angle between *u* and *v*, and *p* the unit vector perpendicular to *u* in their shared plane. A sense vector is a point on that arc:

$$t_{w,s}(\theta)=\cos\theta\,u+\sin\theta\,p$$

- **Halfway:** $\theta=\alpha/2$. Nothing is fitted.
- **Learned:** one angle $\theta_c$ per concept, shared by every word with that concept and limited to ±90°.
- **Controls:** $\theta=0$ (the word itself, so all its senses coincide) and $\theta=\alpha$ (the anchor itself).

A sense with no anchor (*sweet*/sugary) keeps the plain word direction.

## A3. What the sense vectors were measured against

The target word was replaced by `[MASK]`. BERT's **last-layer** state at that position was projected, $q=\mathrm{unit}(Wh+b)$, and compared with the sense vectors of the **known** word *w*:

$$P(s\mid h,w)=\frac{\exp(q\cdot t_{w,s}/\tau)}{\sum_{r\in S(w)}\exp(q\cdot t_{w,r}/\tau)},\qquad \tau=0.1$$

For "That concert was [MASK]!", *q* is compared with *sick*/great and *sick*/ill. *W* is a full 768 × 768 matrix, trained by cross-entropy on 321 to 333 made-up sentences, depending on the condition. The angular scores are

$$m=\angle(q,t_{\text{other}})-\angle(q,t_{\text{gold}}),\qquad \tilde m=m\,/\,\angle(t_{\text{gold}},t_{\text{other}})$$

$\tilde m$ is a relative score between −1 and 1. It says which side of the middle the query falls on, and how far. It does not say how close the query is to the gold vector.

So the finished experiments ask one narrow question: **can context alone, read at the last layer, choose between the known senses of a known word?** They never showed the head the word in its sentence, never asked it to identify the word, and never read an earlier layer.

## A4. Results

| Experiment | Result **[ours]** |
|---|---|
| **Observed senses** ([#4579](https://github.com/s243a/UnifyWeaver/blob/1558785/examples/observed_word_sense/README.md)), no projection, *sick*, *cool*, *can*, *fly* | At the target token (a secondary readout), clusters of the masked state match the senses perfectly (ARI 1.00). With the word visible, *sick* and *cool* are lower (0.81 each). One layer, one made-up corpus. |
| **Compatibility run** ([#4589](https://github.com/s243a/UnifyWeaver/pull/4589)) | Halfway and learned both get 31–32 of 32 *sick*/*cool* rows. They can't separate *can* and *fly*, whose senses have no anchor. |
| **Locked run v1** ([#4598](https://github.com/s243a/UnifyWeaver/pull/4598)), primary: learned beats halfway at ranking *sick*/great sentences, 2 training examples | **Not supported:** +0.045, 95% CI [0.00, 0.15]. The test was at its ceiling: raw masked-state cosine already won 21 of 22, the same as halfway. |
| **Crossed run v1** ([#4600](https://github.com/s243a/UnifyWeaver/pull/4600)), primary: *sick*/great with register controlled | **Untestable:** 15 matched families, 16 needed. |
| **Crossed run v1**, secondary: *cool*/chilly, 2 training examples, learned − halfway on $\tilde m$ | **Not supported, and reversed:** −0.159, 95% CI [−0.188, −0.127], 17 families. |

Descriptive findings from the crossed run (*cool*, 17 matched families). None of them replaces the locked decisions.

| Rare sense (*cool*/chilly) | Right sense, 0 examples | Right sense, 2 examples | Mean $\tilde m$, 2 examples | Angle between the two senses, 2 examples |
|---|---|---|---|---|
| Halfway | 0.91 | 0.88 | 0.50 | 39° |
| Learned | 0.71 | 0.88 | 0.34 | 79° |
| Anchor itself | 0.41 | 0.88 | 0.24 | 71° |
| Free key per sense | 0.00 | 0.82 | 0.08 | 165° |
| Word only | 0.50 (tie) | 0.50 (tie) | undefined | 0° |

- **A fixed construction can place a sense that has no training examples.** At zero examples halfway picks *cool*/chilly 91% of the time, while a freely learned key never does. This is one word, seen after the fact.
- **The head uses more than topic.** On sentence quads where the topic points the wrong way, halfway and learned win 0.76 and 0.82 of the comparisons, against 0.41 for the raw masked state.
- **The choice of reference point matters.** Measured against the average projected training sentence instead of the sense vector, learned is slightly ahead at 2 examples (+0.041 [0.026, 0.061] on *cool*).

## A5. What the learned rotation actually learned

This comes from comparing two committed files, [`preflight_v2.json`](https://github.com/s243a/UnifyWeaver/blob/65ba161/examples/masked_sense_mapping/results/preflight_v2.json) (each *α*) and [`locked_run_v1.json`](https://github.com/s243a/UnifyWeaver/blob/65ba161/examples/masked_sense_mapping/results/locked_run_v1.json) (each fitted *θ*). No new run was needed.

| *sick*/great, 2 examples | Fitted angle | *α* of the words sharing it | Where the sense vectors end up **[ours]** |
|---|---|---|---|
| Praise | 70.7° | *sick* 70.4°, *sweet* 66.4°, *cool* 61.4°, *wicked* 60.6° | 0.3° to 10.1° **past** *awesome* |
| Cold temperature | 68.8° | *icy* 58.5°, *cool* 57.7°, *chilly* 56.3° | 10.4° to 12.6° past *cold* |
| Illness | 77.8° | *green* 77.8°, *rough* 71.9°, *sick* 60.3° | 0.0° to 17.5° past *ill* |

The fitted *sick*/great vector is therefore almost the word *awesome*, and close to 70° away from *sick*. The same happens in the *cool*/chilly run at 2 examples: all three angles are past every anchor. At 6 examples for *sick*/great, the angles stop just short of the anchor for *sick* (praise) and *green* (illness).

**Our experiments could not see whether this has a cost.** The head was told the word and scored only that word's senses, so there was no direct penalty for confusing one word with another **[math]**. That does not prove that word identity is lost. It is the strongest reason to test it next, with the anchor words among the possible answers.

## A6. Limits of Part A

- One model, the last layer only, made-up and model-reviewed sentences, one optimizer seed in the locked runs.
- The projection has about 590,000 weights for about 330 training sentences. Held-out families limit memorisation, but a projection this large says what *can* be read out, not what BERT uses.
- *sick*, *wicked* and *sweet* have only casual praise sentences, so praise and register are partly mixed there.

---

# Part B. Proposal: every layer, one dictionary

```mermaid
flowchart LR
    X[Sentence, intact or masked] --> B[Frozen BERT]
    B --> H0[Layer 0 state]
    B --> H1[Layer 1 state]
    B --> H12[... Layer 12 state]
    H0 --> P0[Projection 0]
    H1 --> P1[Projection 1]
    H12 --> P12[Projection 12]
    P0 --> D[(One shared word–sense dictionary)]
    P1 --> D
    P12 --> D
    D --> M[Word · sense given word · both · angles]
```

## B1. The dictionary

One table of unit vectors in the space of BERT's input embeddings, identical for every layer:

- **Sense entries** $t_{w,s}$ for each declared word and sense, built as in A2 or B3.
- **The anchor words** (*awesome*, *cold*, *ill*) as entries of their own, with training sentences. Without them, a sense vector that has become its anchor would still go unnoticed.
- **Other words**, one entry each (their plain direction), so that naming the word is a real test. Proposed size: 200 to 1,000 single-WordPiece words, fixed before any state is computed.

A representative subset of the other words needs sentences of its own, some for training and some words held out completely. Words that only ever serve as wrong answers would not test word recovery in general.

**Why share it?** With one fixed dictionary, the angle between two senses is the same at every layer. A change in $\tilde m$ from layer to layer must then come from the query and not from the ruler **[math]**. That removes, across layers, the very confound that made learned and halfway hard to compare in A4. It returns whenever two *different* dictionaries are compared, so those comparisons always show raw margin and separation side by side.

## B2. One projection per layer, one joint score

For layer ℓ = 1…12, plus layer 0 (the embedding output) as a control:

$$q_\ell=\mathrm{unit}(W_\ell h_\ell+b_\ell),\qquad P_\ell(w,s\mid h)=\frac{\exp(q_\ell\cdot t_{w,s}/\tau)}{\sum_{(w',s')}\exp(q_\ell\cdot t_{w',s'}/\tau)}$$

This one score contains everything we want to measure **[math]**:

$$P_\ell(w,s\mid h)=P_\ell(w\mid h)\;P_\ell(s\mid h,w),\qquad P_\ell(w\mid h)=\sum_{s\in S(w)}P_\ell(w,s\mid h)$$

The second factor is **exactly the head from Part A**. The finished experiments trained and tested only that factor, at ℓ = 12, with the target masked. The proposal adds the word factor, the other layers and the other inputs.

- **Same dimension is not the same space.** Both sides have 768 numbers, but that does not align them. The projection has to learn the alignment.
- **Words with more senses get a head start** in $P(w\mid h)$, because more terms are summed. Fixed in advance: training divides each word's total by its number of senses, $|S(w)|$. The sense factor does not change. Results are also given without the correction. The main word score (B6) uses the top single entry, which has no such sum.
- **Temperature.** At τ = 0.1, a query sitting exactly on a halfway sense vector for *sick* gets only 0.91 even against its one sibling sense. With 1,000 other words 70° away it drops to 0.40. So τ needs to be smaller for the joint score. Proposed rule, using the dictionary alone: the largest τ in {0.1, 0.05, 0.025} at which a query sitting exactly on any entry of the halfway dictionary gives it at least 0.9. That τ is then frozen for every arm and never tuned on test results. If no value qualifies, for example because two entries nearly coincide, we list the entries and bring them back for review instead of quietly changing the dictionary. The replication arm (B7) keeps 0.1. **The check gave τ = 0.025** (see *Dictionary check*). The 0.9 is a diagnostic of scale, not the highest probability a query can reach.
- **Bare words are not neutral.** The plain direction *u* is closer to whichever sense has the nearer anchor: for *sick*, 30.2° to ill and 35.2° to great. So a query that carries only the word still leans toward one sense (B5).

## B3. Normalised addition and rotation

The additive construction is $t=\mathrm{unit}(u+\lambda v)$. It lies on the same arc as the rotation, at angle **[math]**

$$\theta(\lambda,\alpha)=\operatorname{atan2}(\lambda\sin\alpha,\;1+\lambda\cos\alpha),\qquad \lambda=\frac{\sin\theta}{\sin(\alpha-\theta)}\ \text{ for } 0\le\theta<\alpha$$

1. **At λ = 1 they are the same vector.** $\mathrm{unit}(u+v)$ is the halfway rotation for every *α* (unless *u* and *v* are opposite). This needs unit vectors: adding raw embeddings gives λ = ‖E[anchor]‖ / ‖E[word]‖ instead.
2. **For one word there is no difference inside the arc.** Any *θ* between 0 and *α* has a matching λ. The two can only be told apart by **sharing** one number across words with different *α*.
3. **Sharing λ is not sharing θ.** With λ = 1, the angle is 30.3° for *wicked* and 35.2° for *sick*. With a shared *θ*, both get the same angle.
4. **Addition cannot pass the anchor.** With λ ≥ 0 the vector approaches *v* but never goes beyond it. Rotation can. Every anchored angle in the A5 table is at or past its anchor, so the additive form cannot reproduce that fit. This is why the table below has two rotation arms.

**How visible would the difference be?** At λ = 1, the best single *θ* per concept misses the additive angles by at most 2.5° for praise, 0.6° for cold temperature and 4.4° for illness **[math]**. That is small next to a 39° gap between senses. With the present words the two forms are almost the same construction, unless the fit wants to leave the arc. A fair comparison needs concept words with a wide spread of *α*, picked from the input table alone before any state is seen.

| Dictionary | One number per concept | Purpose |
|---|---|---|
| **Halfway** (main) | none | Fixed; λ = 1 and θ = α/2 at once |
| **Additive** | λ_c ≥ 0, starts at 1 | Construction comparison |
| **Rotation, inside the arc** | θ_c between 0 and the smallest *α* among the concept's words, starts at half the mean *α* | Construction comparison, like for like with additive |
| **Rotation, free** | θ_c within ±90°, same start | Can pass the anchor, as in Part A |
| **Word only** | none | Control: words but no senses |
| **Anchor** | none | Control: senses but few words |
| **Free keys, shared** | a free vector per sense entry, one table for all layers | Control: drops the construction, keeps the sharing |
| **Free keys, per layer** | a free vector per sense entry *and layer* | Control: drops both |

In both free-key controls the other words stay fixed. Free keys add parameters, so their size is reported beside every comparison. A word left out of training has no fitted sense keys at all, so its result is listed separately and not read as a limit of the projection. Such a key still moves: every word loss pushes it away through the softmax **[math]**. The number of rows that pull toward each key, and that only push it, is reported.

λ_c, θ_c and the shared free keys are fitted **once, jointly over all layers**, with equal weight per layer. Fitting them per layer would give 13 dictionaries. For the same reason one training epoch is kept for all layers, under every dictionary. Each layer's own best epoch is only a diagnostic. We report each layer's gradient on them, to show whether a few layers dominate.

## B4. Six input conditions

Drawn afresh for each sentence in each epoch, from a locked seed:

| | Input | Share | Hidden | Word loss | Sense loss |
|---|---|---|---|---|---|
| C1 | Whole sentence intact | 50% | nothing | on | on |
| C2 | Target masked, context intact | 15% | the target | admissible-word rule | on, given the word, if the context supports its sense |
| C3 | Random single tokens masked | 10% | about 15% of context WordPieces | on | evidence rule |
| C4 | Random whole words masked | 10% | every piece of chosen words, about 15% of context WordPieces | on | evidence rule |
| C5 | Random phrase or idiom masked | 10% | one marked phrase, so the length varies | on | evidence rule |
| C6 | Target intact, all context masked | 5% | every context token | on | off |

The target stays visible in C3 to C6. If it is part of the idiom, only the rest of the idiom is masked. These shares are a starting proposal, not known to be optimal.

**The control is 100% C1**, with the same splits, sentence order, starting weights, number of epochs, batches and stopping rule. Both arms see each sentence once per epoch.

**Picking the epoch.** Both arms use the same validation score: half the loss on intact sentences (C1), half on partly masked ones with a clue still visible (C3 to C5, equal weights). C2 and C6 are reported and never used to pick.

**Masks belong to the sentence.** Each is drawn from the locked seed, the epoch and the sentence's id, so adding or reordering sentences changes no other mask.

**What the current sentences can't support yet.** Our corpus has short sentences: a median of 11 tokens, counting punctuation (simple split, not BERT's tokenizer). Fifteen percent of the context is then one or two tokens. C3 and C4 also differ only where a context word splits into several WordPieces, which everyday words rarely do. The check confirms it: 3.3% of context words split, and 15% is one token in 273 of 927 sentences, two in 619 and three in 35 **[ours]**. So the new corpus needs longer sentences and less common words. Before anything is locked, a count from the tokenizer and the clue marks alone shows how many distinct masks each condition gives. If C3 and C4 turn out to be the same, they are pooled in the evaluation.

## B5. Don't demand an answer the input doesn't contain

Training on the original label when masking has removed the clue would teach guessing.

1. **Mark the clues first.** Both blind reviewers mark, in every sentence, each *set* of words that is enough to settle the sense, including clues that only work together, and the phrases usable for C5. The marks are frozen with the corpus, before any state is computed.
2. **Evidence rule for C3 to C5.** If at least one complete clue set is still visible, the gold sense is the target. If none is, the sense loss is off for that sentence.
3. **C6 has no sense loss either.** Its share of the mixture trains word identity from the word alone.
4. **A separate arm teaches uncertainty.** It gives equal probability to the word's senses, but only on inputs verified to be identical for both senses of a balanced pair (C6 in the mixture). Rows where no *marked* clue is left get no sense loss in any arm, because something may still show. It is a training choice, so it stays out of the main arm.
5. **C2 trains the word only where the context supports it.** The reviewers list which dictionary words fit the blank naturally. The loss rewards the total probability of that set, and never insists on the original word when others fit too. Where the reviewers disagree, or almost anything fits, the word loss is off. The rule and the "almost anything fits" cutoff are fixed before any test outcome is seen. Recovering the exact original word and recovering any admissible word are two separate scores, with BERT's own masked-word prediction beside them.

A missing clue mark does not prove that no evidence is left. So the reviewers also read a blind sample of the actual masked sentences, and their agreement with the rule is reported. Rows with no visible clue set are never counted as errors against the original label. **They aren't proof of missing evidence either** (measured in D4), so they don't count as abstention rows. The abstention set holds only **indistinguishable pairs**, inputs that are identical for both senses: every WordPiece at which the two sense sentences of a family differ is hidden, or all context is (C6). The shared words may still favour one sense, but nothing in the input says which sentence of the pair it is. Identity comes before any clue mark, and is checked on the encoded ids, attention mask, segments, positions and target place. Both kinds are reported apart, with the share of context they hide. They are a controlled test, not calibration on naturally unclear text.

The loss per sentence is word cross-entropy plus sense cross-entropy, each switched as above. With both on and before the sense-count correction, this equals the joint cross-entropy of B2 **[math]**.

## B6. Four kinds of score, never merged

| Score | Definition | What it answers |
|---|---|---|
| **Word identity** | The top entry in the whole dictionary belongs to the right word | Which word is it? |
| **Sense given the word** | The top entry among the right word's senses is the right sense, ties shared | Which sense, if we know the word? (Part A's score) |
| **Joint** | The top entry in the whole dictionary is exactly the right word and sense | Do we get both at once? |
| **Angles** | Raw margin *m*, separation, $\tilde m$, and the plain angle to the gold entry | Where does the query sit? |

With these definitions, **joint is right exactly when word and sense are both right** **[math]**: if the top entry has the right word, it is also the best of that word's senses. So joint can never exceed either score, and comparing it with their product shows whether word errors and sense errors fall on the same sentences. This holds for the *top entry*, with one tie rule everywhere. It does not hold for the word with the largest total $P(w\mid h)$, which can be a different word, so that score is reported separately.

Reported beside them:

- Word identity separately for **words seen in training and words never seen**. A large projection can memorise a few target words; it can't do that for unseen ones.
- Results averaged so that each sense counts equally, and word accuracy limited to words the dictionary contains.
- Log loss, calibration, and accuracy at matched coverage.
- For no-evidence rows: the spread of the sense probabilities and how often the head abstains.
- Angles against the dictionary and against training-only centroids in **separate** tables. Rules from the earlier runs stay: at least 5° between senses, $|m|$ never above the separation, and missing values shown as missing.
- For the dictionary itself: each entry's nearest neighbour from another word.

Each trained projection is tested on all six conditions separately, with test masks fixed in advance. C3 and C4 are also tested at 30% and 50%, which training never uses.

**What each condition should show**

| Test input | Word | Sense given word |
|---|---|---|
| C1 intact | available | available; **the main comparison** |
| C2 target masked | only as far as the context narrows it | available from context; links to Part A |
| C3–C5, clue visible | available | available, with less context |
| C3–C5, no marked clue left | available | unknown: something may still show. Reported apart, never scored as an error |
| Every differing WordPiece hidden | available | uncertain is the right answer, by construction |
| C6 context masked | available | **control:** no context words, so only priors, position, length and mask pattern |
| Layer 0, any | available if visible | **control:** no context has been mixed in, only priors and position |

Beating chance in a control row is not automatically a leak. Each is compared with a simple baseline that sees only the sense frequencies, target position, sentence length and mask pattern.

## B7. Hypotheses and decision rules

All **[hyp]**. Nothing here is evidence yet.

| | Prediction | It fails if |
|---|---|---|
| **H1, primary** | Mixed training improves joint accuracy on partly masked sentences (C3–C5, clue visible, 15%) without a meaningful loss on intact ones | Either half fails (rule below) |
| **H2** | Sense given the word is no better than the simple baseline at layer 0 and improves with depth. The last layer is not the best | Layer 0 beats the baseline, or the last layer is best |
| **H3** | Word identity on intact input is high from layer 0 and stays usable throughout | It falls sharply in some layers |
| **H4** | One shared, constructed dictionary costs little | Either free-key control is clearly better at most layers. Comparing the two controls shows how much is due to sharing |
| **H5** | With the word loss on, the freely rotating angles move back inside the arc. In one extra arm without it, they pass the anchor as in A5 and word identity suffers | Angles stay past the anchor, or word identity is unaffected |
| **H6** | Additive and inside-the-arc rotation perform equivalently, on words chosen for a wide spread of *α* without looking at any contextual score | Their difference leaves a preset equivalence band |
| **H7** | On held-out inputs that are identical for both senses (B5), the equal-probability arm is less overconfident than the mixed arm, which differs from it in nothing else. Measured by how far a pair's mean log loss exceeds log 2 | It isn't less overconfident |

**Primary rule (H1).** Halfway dictionary. Average over layers 1 to 12, so that no layer is picked after the fact. For the second half, average the masks within a sentence, then C3, C4 and C5 with equal weight (or C5 one half and the pooled C3 and C4 one half, if the count in B4 shows they are the same), then families with equal weight. Both arms see the same test rows and the same fixed masks. Mixed minus intact-only, paired by family, 10,000 bootstrap draws over families. A manifest fixed before any score lists every sentence, mask, eligible family, layer, weight and δ. A family is eligible if it has an intact sentence and, in each of C3, C4 and C5, one with a clue visible. A missing, extra or repeated score stops the analysis. H1 is supported only if **both** hold:

1. On C1, the lower 95% bound for joint accuracy is above −δ.
2. On C3–C5 with a clue visible, the lower 95% bound for joint accuracy is above 0.

Joint accuracy can hit its ceiling when the target is visible, so sense given the word is always printed beside it. Per-layer curves are descriptive and get simultaneous bands, since 12 layers give 12 chances to be lucky. H2 to H7 are secondary and cannot rescue H1.

**This needs more sentences than we have.** Rough number of independent test families, giving each half 90% power so that both together keep at least 80%. For the first half, δ is the loss we accept and the true difference is taken as zero. For the second, read δ as the smallest gain that would matter, also fixed in advance.

| Spread of the per-family difference (SD) | δ = 0.03 | δ = 0.05 | δ = 0.10 |
|---|---|---|---|
| 0.2 | 467 | 169 | 43 |
| 0.3 | 1,051 | 379 | 95 |

Our crossed set has 21 and 23 usable families, and its scores have already been seen. H1 needs a fresh locked test set. **δ is a judgement about how much accuracy on ordinary sentences is worth giving up**, and is fixed before any score is seen. Development data only sets the sample size.

**Replication check.** At layer 12, with C2 only, the Part A inventory, τ = 0.1 and the Part A splits, the new code must reproduce locked run v1's full receipt. If it doesn't, stop. The synthetic tests, which match the old head's loss, gradients and a 60-epoch fit, do not replace this.

**Other controls.** Raw per-layer states against training centroids, with no projection. BERT's own word-prediction head applied to each layer. A low-rank projection of a rank declared beforehand, to see how much capacity matters and whether it names unseen words better. A learning curve for unseen words against the number of training words. In a made-up 24-dimensional world, 10 training words gave 5% on unseen words, 50 gave 88% and 100 gave 95%, so the present 415 other words are a pilot size, not a settled one. Several optimizer seeds, averaged within a family and never counted as extra data.

## B8. Kept for later: rotating toward real usage

Would the average contextual state of a sense be a better direction than a single anchor word? This is a good question, and Part A does not answer it. It needs three things first:

- a map from the contextual space into the dictionary's space, fitted without the sense labels being tested;
- centroids from training sentences only. With two examples such a centroid is very noisy, and with none it doesn't exist, whereas an anchor is always available;
- one declared source layer, so that the dictionary stays common to all layers.

It would then be one more dictionary in the B3 table, reported as exploratory.

---

# Related work

| Work | What it does | What it shares with this proposal | What differs here |
|---|---|---|---|
| [**SenseBERT**](https://aclanthology.org/2020.acl-main.423/) (Levine et al., ACL 2020) | Pre-trains BERT to predict masked words *and* their WordNet supersenses. Adds a supersense vector to the word's input embedding: $(W+SM)x+p$ | Joint word and sense targets; adding a category vector to a word vector | It trains the model itself. Its 45 supersenses are broad categories (26 noun, 15 verb, 3 adjective, 1 adverb), so *sick*/great and *sick*/ill may not separate well. The sum is not normalised |
| [**LMMS Reloaded**](https://orca.cardiff.ac.uk/id/eprint/148612/1/AIJ___LMMS_Extension_Jose.pdf) (Loureiro, Jorge and Camacho-Collados, *Artificial Intelligence*, 2022) | Builds sense embeddings as averages of contextual states, pooled across layers with weights from probing | Sense information by layer; sense vectors in one table | Its vectors come from annotated usage; ours are built from two word embeddings. It pools the layers into one vector; we keep a readout for each |
| [**Tuned Lens**](https://arxiv.org/abs/2303.08112) (Belrose et al., 2023) | Learns one affine map per layer of a frozen model, so each layer can be read as a word prediction | Frozen model, one affine map per layer, one shared output table | It predicts words only. It is trained to match the model's own final prediction, not labels, and tested on autoregressive models that normalise before each block. BERT normalises after, and is not covered |

What these papers already tell us **[lit]**:

- **The last layer is probably the wrong place to look.** In the models and two tasks that LMMS Reloaded tested, disambiguation and sense matching, the last layer was never the best one. For `bert-base-uncased` the second-to-last was best for disambiguation (F1 73.0 against 71.9) and the eighth from the end for matching. All of Part A used the last layer.
- **Trained readouts can learn things the model doesn't use.** Tuned Lens avoids labels partly for this reason. We train on labels, so our claims are about what can be *recovered* from a layer.

Closest other work:

- [Coenen et al., 2019](https://arxiv.org/abs/1906.02715) use nearest sense centroids on BERT-base and train a linear sense projection, mainly at the last layer.
- [Vijayakumar et al., 2024](https://arxiv.org/abs/2409.14097) probe senses of ambiguous words in each layer's parts and find that results depend on context length and word position.
- [Choi, 2023](https://arxiv.org/abs/2310.05115) selects sense-relevant dimensions layer by layer with BERT frozen.
- [AutoExtend](https://aclanthology.org/P15-1173/) (Rothe and Schütze, 2015) and [SW2V](https://arxiv.org/abs/1612.02703) (Mancini et al., 2017) put words and senses in one space. In AutoExtend a word is the *sum* of its senses' vectors.
- [Hewitt and Liang, 2019](https://arxiv.org/abs/1909.03368) show why a strong probe needs a memorisation control. B6 uses unseen words for this.

**Novelty.** The parts are known. In a short literature search we did not find the combination: per-layer projections of a frozen model into one fixed, geometrically built word–sense dictionary. That is not proof that nobody has done it.

---

# Dictionary check (step 2, done)

Run on John's PC on Dec 24, on the pinned `bert-base-uncased` tokenizer and input table only. Receipt: [`dictionary_check_v1.json`](https://github.com/s243a/UnifyWeaver/blob/1c5c7c4/examples/layerwise_word_sense/results/dictionary_check_v1.json) in draft [#4606](https://github.com/s243a/UnifyWeaver/pull/4606). All **[ours]**.

- **Entries:** 435 for 427 words: 16 senses, 3 anchors, and plain directions for the rest. None coincide. The closest halfway pair is *icy*/cold and *chilly*/cold, 27.3° apart.
- **τ = 0.025**, the smallest value on the grid. The worst entry gets 0.96. At 0.05 nine entries fall below 0.9, and at 0.1 all do.
- **Addition against rotation stays hard to separate.** With every candidate word added, the best shared angle still misses the λ = 1 angles by at most 4.7° for praise, 4.2° for cold temperature and 4.8° for illness. H6 stays secondary, and wider words are still needed.
- **C3 and C4 are nearly the same** on the finished corpora (B4).

---

# Development pilot (done, not evidence)

Run on John's PC on Dec 25 with sentences already used in Part A, so **it can't support or reject any hypothesis here**. Inputs were C1, C2 and C6, because the old sentences have no clue marks. Setup, table and cautions: [README](https://github.com/s243a/UnifyWeaver/blob/44093e9/examples/layerwise_word_sense/README.md#development-pilot-layer_pilotpy).

![Sense accuracy and unseen-word naming by layer](https://raw.githubusercontent.com/s243a/UnifyWeaver/44093e9/examples/layerwise_word_sense/results/layer_pilot_v1.png)

What it saw **[ours, exploratory]**, on crossed sentences that no arm trained on:

- Sense given the word is at chance at layer 0 on whole sentences, 0.75 at layer 1, 0.95 from layer 6 to 9 and 0.92 at layer 12.
- The words with declared senses are always named when visible, so joint accuracy equals sense accuracy there.
- Words never trained on are named 5% to 15% of the time with a full projection. With rank 64 it is 48% at layer 0 and 6% at layer 12.
- The free rotation angles stayed 17° to 35° short of the anchors, where Part A's went past them. Temperature and inputs changed too, so the cause is open.
- With the target hidden, raw states against training centroids reach 0.97 at layer 12, above the 0.93 of the trained projection. So the pilot shows that training on matching masks helps the *readout* (0.73 to 0.93). It does not show the projection beating BERT's own states.
- Every test word was already an entry in the dictionary. "Never trained on" here means never used as a training target, not an open vocabulary.

**What it changes in the plan, none of it a rule or a threshold:**

1. **Balance position and length within each word.** With all context hidden, raw states still pick the right sense 58% to 73% of the time. The old sentences carry a cue that needs no words.
2. **Make word identity hard enough to matter.** H1's joint score needs more words with senses, their anchors among the test words, and near neighbours. Otherwise it only repeats the sense score.
3. **Train more words, and keep the low-rank arm.**
4. **Allow more epochs.** Every arm's best epoch was the last one allowed, 200, so convergence is not established.
5. **Size H1 from a separate development pool with clue marks,** not from this pilot, whose scores sit near 1.

---

# Development pool (step 5a, done)

*Plan reviewed by dot on Dec 25: cleared for writing and blind review, not yet for a BERT run. The sentences are written, reviewed blind by Claude and Gemini, and frozen. dot agrees with the two changes the first review led to (D4).*

A small set of new sentences with clue marks. It is the first place where C3 to C5 can run. **It is for development only:** it sizes H1 and tests the writing rules. It can't support any hypothesis, and none of its sentences may enter the locked test.

## D1. What it may and may not settle

| May settle | May not change |
|---|---|
| How many test families H1 needs | H1 itself, δ, the layer weights, the averaging rule |
| Whether C3 and C4 are pooled (rule in D4) | The 50/15/10/10/10/5 mixture |
| The epoch limit, one rule for both arms | Which arm is primary (halfway) |
| How many other words to train, and whether rank 64 stays as a secondary arm | H2 to H7 and their failure rules |
| Which words and writing rules survive review | |

## D2. Words

Sixteen words with two senses each: the eight we have and eight more. All are single WordPieces and already in the dictionary check's candidate list. The angles are to the concept's anchor, from that check **[ours]**.

| Concept, anchor | Have | Add | Range of *α* |
|---|---|---|---|
| Praise, *awesome* | *sick*, *cool*, *wicked*, *sweet* | *neat*/tidy, *solid*/firm, *brilliant*/bright | 57.8° to 70.4° |
| Cold temperature, *cold* | *cool*, *chilly*, *icy* | *bitter*/taste, *crisp*/crunchy, *raw*/uncooked | 56.3° to 69.8° |
| Illness, *ill* | *sick*, *green*, *rough* | *faint*/dim, *funny*/amusing | 60.3° to 77.8° |

The new words' second senses have no anchor, so they keep the plain word direction, like *sweet*/sugary (A2). **Each anchored sense must really mean what its anchor means.** Before the word list is fixed, both reviewers judge it from two plain example phrases, such as a *bitter* wind for *cold* or a *funny* stomach for *ill*. A word that fails is dropped, or replaced from the same candidate list. The dictionary check and its τ rule are rerun on the longer list before any sentence goes through BERT.

**Confusable words are real targets, not only wrong answers.** Each family also has one sentence whose target is a neighbour: the concept's anchor in half the families, and in the other half the closest dictionary word that reads naturally there (for *cool*: *chilly*, *icy*). These rows are reported on their own and have **no weight in H1**, which scores only the sense sentences.

## D3. Families

One family is one word in one scene: **two sense sentences and one neighbour sentence.** Eight families per word gives **128 families and 384 sentences**. An illustration, matched by word here; WordPieces would be checked by the tokenizer:

| Row | Sentence | Clue sets | Phrase for C5 |
|---|---|---|---|
| *cool*/excellent | we loved the visit because the jellyfish room was so **cool** that the kids begged to go back twice. | {loved}, {begged, back} | begged to go back twice |
| *cool*/chilly | we shivered all visit because the jellyfish room was so **cool** that the kids kept their coats zipped up. | {shivered}, {coats, zipped} | kept their coats zipped up |
| neighbour | we shivered all visit because the jellyfish room was so **cold** that the kids kept their coats zipped up. | the same | the same |

**Rules for every family**, checked by a script before any review:

1. **Same WordPiece length, and the target at the same WordPiece position**, in all three sentences.
2. **The C5 phrase covers the same positions** in both sense sentences. If no natural pair allows it, the family is flagged and counted.
3. **At least two clue sets that share no word**, one of them outside the C5 phrase. Both must read naturally: a weak second clue is never forced in, the scene is replaced instead.
4. **18 to 26 WordPieces**, so that 15% hides three or four, and **at least two context words that split**. This serves the C3 and C4 comparison and isn't typical of everyday English.
5. Same scene and same register for both senses. The target appears once. Register is judged with the target hidden, because the word itself gives it away.
6. A scene is used for one word only. If one repeats anyway, all its families go into the same fold.
7. No sentence or scene from Part A, its crossed sets, or the frozen visible-word test ([#4588](https://github.com/s243a/UnifyWeaver/pull/4588)).

**Rule 1 makes two controls exact** **[math]**. With all context hidden (C6), the two sense sentences become the same input. At layer 0, both have the same state at the target for every mask, because only that token, its position and the segment enter. So on C6 at every layer, and on C1 and C2 at layer 0, sense given the word, with ties shared, is exactly one half within each family, by construction. Before any fit, the run checks that these encoded inputs and layer 0 states are identical, and stops if not. The check covers the two sense sentences only, not the neighbour sentence, and not joint accuracy or coverage. Within a family, C3 test masks come from one random stream, so they are the same for both senses. In the old sentences these controls were only near chance, or above it (0.58 to 0.73 for raw states on C6).

C3 masks hide the same positions in both sense sentences. C4 can't promise that, because words split differently. So the baseline that sees only position, length and mask pattern is still reported for every condition.

## D4. Reviews and counts, before any state

1. **Reading.** Two reviewers from different model families, blind to the intended sense: which sense, is it natural, which register, which words fit the blank (C2).
2. **Clue test.** Each reviewer sees the target and one clue set, with every other word hidden, and must pick the sense. A clue set counts only if both reviewers pass it. **Changed after the first round:** the plan also asked that a sentence with all its marked clues hidden be unreadable. That failed for 249 of 256 sentences, because natural sentences carry the sense in many places. So a mark now promises only that a set is *enough*. Instead of that test, each reviewer sees the words that both sense sentences share, which is one input for both senses. A reading there is a leaning of the scene. It is reported and fails nothing. The blind reading of actual masked sentences (B5) stays.
3. **Two rounds of repair at most.** A family that still fails is dropped. We go on only with at least 96 families, and at least 4 for every word that stays. Otherwise the plan comes back to John.
4. **Mask count** from the tokenizer and marks alone:
   - at least 90% of families keep a visible clue in each of C3, C4 and C5;
   - **C3 and C4 stay separate only if at least half of the C3 masks leave a word partly hidden,** which C4 never does. Otherwise they are pooled, with the weights B7 already gives. The share is also listed by word and by family;
   - masks are weighted by distinct hidden pieces. Clue-destroying masks are counted and kept out of H1. C5 spans that contain the target are counted apart from those that don't.

**Result of both reviews and the count** (Dec 25, [README](https://github.com/s243a/UnifyWeaver/blob/dc7de5aef/examples/layerwise_word_sense/README.md#development-pool-dev_poolpy-step-5a), [count](https://github.com/s243a/UnifyWeaver/blob/dc7de5aef/examples/layerwise_word_sense/results/dev_pool_count_v1.json)). All **[ours]**, no BERT:

| Check | Limit | Claude | Gemini | Both |
|---|---|---|---|---|
| Families that pass | at least 96 | 122 of 128, after two repair rounds | 112 of 128 | **108** |
| Fewest families for a word | 4 | 7 | 4 | **4** (*cool*) |
| New words that mean roughly what their anchor means | all that stay | 8 of 8 | 8 of 8 | 8 of 8 |
| Actual masked sentences read as intended, a marked clue left | reported | 96 of 96 | 95 of 96 | |
| The same, no marked clue left | reported | 22 of 24 | 23 of 24 | |

On the 108 families that both reviews keep: every one keeps a clue in each of C3, C4 and C5 at 15% (limit 90%), and 55% of the 15% C3 masks leave a word partly hidden (limit 50%), so **C3 and C4 stay separate**. The result, with a hash of the test masks, is [frozen](https://github.com/s243a/UnifyWeaver/blob/dc7de5aef/examples/layerwise_word_sense/results/dev_pool_freeze_v1.json).

- **No random mask makes a pair indistinguishable.** Over all 128 families, 1,329 of 6,144 C3 and C4 masks hide every marked clue, yet each still shows a WordPiece that differs between the senses. The abstention rows for H7 therefore have to be made on purpose (B5). Hiding every differing WordPiece takes 58% of the context at the median, from 32% to 84%.
- **In 35 families the shared words alone lean one way** for Claude, and in 64 for Gemini. Both senses get the same input there, so the best possible score is still one half.
- **No sentence was changed after the second review.** The 20 dropped families stay in the file. The most common reason is register: one sense sentence reads casual and the other doesn't. In three kept families the two reviewers put the pair on different sides of casual, each for both sentences.
- The first review came from several separate readers of one model family. One of them reported project notes in its start-up context, without labels. Gemini reviewed everything, not a sample, because the labels decide what is trained and scored. It reported a fresh session for each file and no scripts, and gave no version number. The readers agree on all 256 intended senses and on 600 of 638 clue items.

A dry run of the mask code on made-up sentences of this shape (21 WordPieces, two separate clue sets, 4 draws) **[ours]** shows that the rules can be met: a clue survives about 97% of the 15% masks, 85% at 30% and 63% at 50%, and all 300 made-up families are eligible. One split word gives 27% of C3 masks that cut a word (two pieces) or 42% (three pieces). Two split words give 49% to 69%. That is why rule 4 asks for two.

## D5. The run

- **Every family is scored once, by a model that never saw it.** Four folds. With eight families, a word has 5 for training, 1 for picking the epoch and 2 for scoring in each fold. If fewer survive review, the same rule applies: a word's families are ordered by a hash of their ids and dealt in turn to four groups. Each fold scores one group, takes the first family of the next group for picking the epoch, and trains on the rest. A family never splits: its neighbour sentence and all its masks go with it.
- **Main contrast:** halfway dictionary, mixed against intact-only, 3 optimizer seeds, scored exactly as H1 will be. 24 fits.
- **Uncertainty:** the equal-probability arm (B5) in all four folds, one seed, against the mixed arm. 4 fits. Top-entry accuracy is one half there whatever a model believes, so the score is the pair's mean log loss minus log 2. C6 and "every differing WordPiece hidden" are reported apart.
- **Word count and capacity:** full and rank-64 projections with 50, 100, 200 and all available other words as training targets. Mixed training, one fold, one seed. 8 fits, of which one is already in the main contrast.
- **Other words** come from the same sentences: any visible single-WordPiece word can be a target, and one word in five is held out from that. A held-out word can still get a positive word loss, as a neighbour sentence's target or inside the admissible set of a hidden target. So five groups are kept apart: trained as an other word; neighbour target; only in a C2 set; seen in training sentences but never taught; never seen. All are dictionary entries, so none of them measures an open vocabulary.
- **Stopping, the same for all arms:** up to 1,000 epochs, stop after 100 without improvement on the B4 validation score. If the best epoch falls in the last 100, the limit is raised once, to 2,000, for both arms. If that isn't enough, we say so and lock nothing. In code this is simply a limit of 2,000: a fit still running at 1,000 must have had its best epoch in the last 100 **[math]**.
- **C2's word loss** is on only if both reviewers list the original word, their two lists share at least half of all words named, and the shared set has at most 8 of the 33 listed words. Fixed before any state. It is on for 157 of 216 sense sentences. Two scores are reported: the original word on top, over all sentences, and any admissible word on top, over the 157, where a word that fits is no mistake. Beside them stands BERT's own masked-word head on the same states, over the dictionary's words.
- **One change to B4:** training masks are picked afresh each epoch from a fixed bank of 8 C3 and 8 C4 masks per sentence, not drawn without limit, which would need a new BERT state almost every time. The condition shares stay as they are. Training, epoch-picking and scoring masks are three separate banks, frozen and hashed before any state. Rows that train other words get 2 and 2, which halves the number of states. A sentence with fewer distinct masks keeps the ones it has, and nothing is repeated to fill the bank. Shortages, and masks that appear in more than one bank, are listed. A sentence whose bank lacks the drawn condition sits that epoch out, and other words have no C2, so the mixture that is really used differs by kind of sentence. The report gives drawn and used shares for each kind.
- **Beside every score:** layer 0, the position, length and mask-pattern baseline, raw states against training centroids, and sense given the word next to joint.

**Cost.** 23,886 input variants and about 1 GB of states, which are deleted afterwards. At real size an epoch takes about 1 second, so 35 fits take about 10 hours of CPU if each needs 1,000 epochs, and up to 20 at the limit. Finished fits are kept, so the run can be interrupted.

**One receipt, before any state.** It holds John's δ, the model as loaded, the input table, the dictionary, the plan, the code and the library versions. It is written once, the states carry its digest, and every shard and restart must find the same facts. States that are reused are checked again for equal inputs and equal layer 0, not just by their own hash.

**Result (Dec 26): run once on John's PC with δ = 0.05** **[ours]**, development only ([report](https://github.com/s243a/UnifyWeaver/blob/bacb60494/examples/layerwise_word_sense/results/dev_run_v1.json), [receipt](https://github.com/s243a/UnifyWeaver/blob/bacb60494/examples/layerwise_word_sense/results/dev_run_receipt_v1.json), tables and figure in the [code's README](https://github.com/s243a/UnifyWeaver/blob/feat/layerwise-word-sense/examples/layerwise_word_sense/README.md)). All 35 fits settled, none past 1,000 epochs. The report step failed at first on a number type. It was finished by a separate wrapper that leaves the locked code, the states and the fits as they were.

| Average over layers 1 to 12 | Trained on whole sentences | Trained on the mixture |
|---|---|---|
| Word and sense, partly masked (C3 to C5, 15%, a marked clue left) | 0.880 | 0.900 |
| Word and sense, whole sentence | 0.936 | 0.939 |

- **The direction is the one H1 predicts, and the gain is small:** 0.021 on partly masked sentences, 0.016 to 0.024 in every fold, and nothing lost on whole ones. These sentences can't test H1.
- **Sense by depth** (mixture, whole sentence): 0.50 at layer 0, 0.89 at layer 1, 0.96 at layer 7, 0.97 at layer 12. The last layer isn't worse here, unlike in the pilot.
- **The projection isn't what makes the sense readable.** Raw states against training centroids do about as well at most layers. They are told the word and are fitted for each condition apart, so this isn't a like-for-like race, but there is no evidence that the projection reads more sense than this simpler baseline. H1 doesn't ask that: it compares two ways of training. To claim a benefit of the projection itself, a matched raw-centroid comparison would have to be fixed beforehand, as a secondary test. Position, length and mask alone give 0.50 to 0.53, so the cue found in the old sentences is gone.
- **Joint is again close to sense alone.** The sense words are nearly always named when visible, so the two scores differ by at most 0.008 at any layer. **H1 keeps its joint score**, because an endpoint isn't switched after seeing development results. But on these words, with the target visible, it is in effect a test of sense, and both scores are always printed.
- **Target hidden (C2), layer 12:** the original word is on top in 38% of cases with the mixture and 24% without, and any admissible word in 84% and 62%. BERT's own masked-word head gets 6% and 16% over the same dictionary. That is not a comparison with masked language modelling in general: the projection was trained on this task and these few words.
- **Taught doubt hardly carries over.** Even odds were taught on C6 only. There the excess log loss falls from 0.7–1.4 to 0.04 or less from layer 2 up. On pairs with only the differing WordPieces hidden it stays at 0.4 to 0.6, and from layer 9 up the teaching moves it by about 0.03. Training on C6 doesn't reliably generalise to other inputs that are the same for both senses.
- **Words that were never trained on** are named 20% to 31% of the time at layer 12 with all other words as training targets, and 0 to 1% with 50 to 200.

## D6. From the pool to the locked test

For each half of H1, take the mixed minus intact-only difference per family, averaged over seeds first, and its standard deviation (SD) over families. Then

$$n=\left(\frac{(1.96+1.28)\,\mathrm{SD}_{\text{up}}}{e}\right)^2$$

- $\mathrm{SD}_{\text{up}}$ is the upper end of a one-sided 80% interval from a bootstrap over families, and never below 0.1. With 128 families of roughly normal differences, that adds about 6% to the SD, and 7% with 96.
- *e* is the size of the effect that the test must be able to see. For whole sentences it is δ, assuming that nothing is really lost. For partly masked ones it is an **assumed true gain of 0.05**, which stays 0.05 whatever δ is. It is a planning assumption and not something measured.
- The larger *n* of the two halves counts, divided by the share of families that turned out eligible and rounded up. With *e* = 0.05, an SD of 0.1, 0.2 or 0.3 gives 43, 169 or 379 families.
- The spread between folds and seeds is reported, because H1's bootstrap treats the trained projections as fixed. Folds share training sentences and seeds share everything but the start, so *n* is a planning estimate and not a guaranteed power.
- The mean differences are printed and marked as development. They don't enter the formula.

**What the pool gives (Dec 26)** **[ours]**: an SD of 0.043 on whole sentences and 0.053 on partly masked ones, with upper ends of 0.048 and 0.056. Both are below 0.1, so the floor decides: ***n* = 42 families** at δ = 0.05. No arm is at the ceiling.

**What 42 can't do.** It has 90% power for a true gain of 0.05. If the true gain is 0.02, 42 families would find it about 65% to 70% of the time at the pool's SD. For 90% it would take about 73 families at the measured SD (0.053), 84 at its upper end (0.056) and 263 at the floor of 0.1 **[math]**. These are powers for one half of H1, not for the joint decision.

**Suggested size: 80 eligible, fresh families, 5 for each word** (dot agrees, Dec 26). 42 stays on record as the rule's minimum. The extra families are a decision to recruit more than the rule asks, made before any test sentence is written or locked. The small gain seen in the pool (0.021) is one reason for it, and we say so. The other is balance over 16 words. 80 is not a promise of 90% power for a gain of 0.02. Nothing else changes: δ, the assumed gain of 0.05 in this formula, and H1's rule for success stay as they are. In the pool 108 of 128 families passed both reviews, and *cool* kept only 4 of 8, so about 7 drafts per word are needed to end with 5.

**If both arms sit at the ceiling** (joint accuracy of at least 0.98 on C3 to C5, averaged over layers 1 to 12), the second half of H1 has nothing left to gain. That comes back to John before a larger corpus is written. The threshold stays as it is.

**Nothing is wasted.** After the pool has done its job, its families can be training and validation data for the locked run. Only the test families must be new.

## D7. The locked test's families

**The rule, fixed before any review.** 112 new families, 7 per word. A family is eligible if it passes both blind reviews and keeps a clue under H1's masks. The first five eligible families of each word in a SHA-256 order make the 80. If any word has fewer than five, there is no set.

**The result (Dec 27): three words fell short** **[ours]**. 95 of 112 are eligible. *chilly* has 3, *icy* 4 and *green* 3, and the other 13 words have 5 to 7. Both readers found the intended sense in all 224 sense sentences. The losses are mostly Gemini calling a sentence awkward: *chilly* or *icy* for an unfriendly place, and "was green" for nauseous. The [code draft](https://github.com/s243a/UnifyWeaver/pull/4606) keeps every dropped family with its reason. No BERT model under test has seen any of these sentences.

**The amendment: 48 families, three per word** (John, Dec 27). A single top-up round of 30 new candidates was proposed and dot agreed with it. John chose the smaller set, which the 95 already cover. The change came after both reviews and before any BERT model under test had seen a sentence.

- **Main set:** the first three eligible families of each word, in the SHA-256 order fixed before the reviews. H1 is tested on these 48 alone, with every word weighing the same.
- **Held:** the other 47 eligible families. No BERT model reads them in any part of this test: no states, training, epoch picking or report. The run's manifest must refuse them. They can serve a later test with its own approval, and they can't rescue H1.
- **Awkward:** the 14 families that failed for reading awkwardly and for nothing else. John wants to see how BERT does on such sentences. That is a side look with no claim: it is small, and half of it is *chilly* and *icy*. The same fitted models and mask rules, with counts for word, sense and both by word and condition, beside the main families of the same seven words. The sentences that were really flagged are shown apart from their partners. No interval, test or tuning, in a file of its own. Awkwardness wasn't assigned at random, so a difference wouldn't show that it is the cause.
- **What it costs.** At the pool's spread, 48 families find a true gain of 0.02 about 70% to 74% of the time, 80 would about 89% to 92% **[math]** (normal approximation, with the pool's SD of 0.053 and its upper end of 0.056). For a gain of 0.05 it is above 90% even at the floor of 0.1. All of these are for the partly masked half of H1. So a miss on this test would not show that there is no small gain.
- For the record: 15 rough drafts for the top-up were made in the minutes before its rule was agreed. They are discarded.

**What this does to the claim.** Families are dropped for how they read and for their clue marks, never for a score from BERT or from H1. The test then speaks for sentences that two readers find natural and whose clues survive the masks, and not for every use of these words.

## D8. The locked run's rules (Dec 27, fixed before the run)

Written on John's word, in the [code draft](https://github.com/s243a/UnifyWeaver/pull/4606): `locked_plan.py` fixes, `locked_run.py` computes, and the [README](https://github.com/s243a/UnifyWeaver/blob/feat/layerwise-word-sense/examples/layerwise_word_sense/README.md) has the details. The set, the plan and H1's manifest are pinned by digest. No BERT model under test had read a test sentence when they were fixed.

- **Roles.** No folds. Of the 108 development families, 92 train and 16 pick the epoch, one per word, the first by hash. The 48 main families are scored. 50 candidates are excluded by name and by sentence, down to one visible piece of context: the 47 held ones, and 3 that failed for another reason than awkwardness.
- **Fits.** 11: intact and mixed with three seeds each (H1, H2, H3), and one seed each for the even-odds arm (H7), the two free-key dictionaries (H4), and the free rotation with and without the word loss (H5). Training, masks, temperature and stopping are as in D5.
- **H1** is exactly B7's rule on the 48, with δ = 0.05, and is the only confirmatory test. Seeds are averaged within a sentence. **No score before the gate:** all 11 fits are trained first, and test sentences are scored only if H1's six have settled at 2,000 epochs. If one hasn't, H1 isn't decided, no test score of any fit is computed, and that doesn't allow another try with other settings. A miss is no evidence that there is no smaller effect.
- **Secondary, with exact rules.** The hypotheses in B7 are older than the development run. The numbers here were written after it, and before any test sentence was read by BERT. They are exploratory: they have one seed or no correction for their number, so they can't show that one method is better in general, and none can rescue H1.
  - **H2:** the mean of layers 7 to 12 beats that of layers 1 to 6 on sense given the word, whole sentences, and the last layer isn't the best. Layer 0 is one half by construction, so that part of H2 can't fail here. The last layer was the best in the development run, so H2 may well fail.
  - **H3:** word identity on whole sentences is at least 0.90 at every layer and never falls by more than 0.05 from one to the next.
  - **H4:** it fails if either free-key dictionary is above the halfway one at 7 or more of layers 1 to 12, by the lower edge of a 95% band, in either half of H1. If it holds, the free ones missed this criterion. That isn't equivalence.
  - **H5:** fewer than half of the anchored entries sit at or past their anchor with the word loss, more than half do without it, and word identity is better with it.
  - **H6** isn't tested. These words weren't chosen for a wide spread of *α*.
  - **H7:** on pairs with every differing WordPiece hidden, which no arm is taught, the even-odds arm exceeds log 2 by less than the mixed arm. C6 is what that arm is taught, so it decides nothing.
  - **Projection against raw states,** the matched comparison that D5 asked for: one training centroid per sense and layer, from the same masks with the same expected weights. The projection reads more only if it is ahead in both halves of H1.
- **Side look.** D7's awkward families, in a file of its own, with counts only.
- **Stops.** Any changed pin or fact, a missing score, two answers to one input, or a dictionary entry below 0.9 under the temperature rule. The dictionary now has 1,650 words, so that rule is checked again on the real table before the receipt. A stop comes back to John. The run needs a clean checkout, and its receipt names the commit.

## D9. What the locked run found (Dec 27)

It ran once on John's PC at the version that dot had cleared. All 11 fits settled. Numbers, limits and the figure are in the [README](https://github.com/s243a/UnifyWeaver/blob/feat/layerwise-word-sense/examples/layerwise_word_sense/README.md) of the code draft.

**H1 is supported** **[ours]**. Word and sense both right, mean over layers 1 to 12, 48 fresh families, three seeds averaged, mixture minus whole sentences only:

- **Partly hidden sentences:** 0.938 against 0.903, +0.035 (95%: 0.021 to 0.050). It had to be above 0.
- **Whole sentences:** 0.958 against 0.934, +0.024 (0.007 to 0.044). It had to be above -0.05.

This holds for these 16 words, in short made-up sentences of matched length. The word was named right in practically every case, so it is in effect a result about sense. The interval is over families and treats the trained projections as fixed.

**Secondary, exploratory, uncorrected** **[ours]**:

- **H2 isn't supported.** Sense is already 0.94 at layer 1, and later layers add 0.011 (-0.016 to 0.042).
- **H3 holds:** word identity is 1.00 at every layer, on whole sentences with the word visible.
- **H4's criterion is met:** no clear advantage for either free dictionary at any layer. That is no evidence that they are equal.
- **H5 isn't supported.** No entry reached its anchor, with or without the word loss. The word loss does matter for word identity: 0.76 higher with it.
- **H7 holds:** on inputs it wasn't taught, the even-odds arm's log loss above log 2 is 0.19 nats lower (0.13 to 0.26). It still has 0.29 to 0.61 left, so it isn't calibrated to even odds.
- **Projection against raw states holds:** +0.027 (0.001 to 0.054) on whole sentences and +0.042 (0.023 to 0.064) on partly hidden ones. In the development run the two were about level, so this one needs its own confirmation, with matched training and selection, before anyone relies on it.

---

# Before real sentences run

**BERT and heavy masking.** BERT was pre-trained with 15% of positions selected, and 80% of those replaced by `[MASK]` ([Devlin et al.](https://arxiv.org/abs/1810.04805)) **[lit]**. C6 and the 50% tests are far outside that, so poor results there may reflect unfamiliar input rather than missing information.

**Data.** Made-up or public text only. New families must not repeat any Part A sentence. The two blind reviews from different model families stay, with clue and phrase marks added.

**Order of work.** Each step waits for the one before it, and for John's word.

1. **Done.** John's go-ahead for steps 2 and 3, after dot's review.
2. **Done.** Dictionary check on the input table only: word list, *α* spread, nearest neighbours, τ. Count of split words in the corpus.
3. **Drafted, in [#4606](https://github.com/s243a/UnifyWeaver/pull/4606).** Code and tests on synthetic data and a tiny random BERT.
4. **Done, reproduced.** Replication check at layer 12, on John's PC on Dec 25 with locked run v1's own stored states. All 23,500 values of the receipt agree, to within 1.4 × 10⁻¹³ against a limit of 10⁻⁶ set beforehand ([`replication_v1.json`](https://github.com/s243a/UnifyWeaver/blob/52c1226/examples/layerwise_word_sense/results/replication_v1.json)) **[ours]**. This checks the code and adds nothing about BERT.
5. New sentences and the run's rules, in four parts:
   - **5a, done.** The pool is written, reviewed twice and frozen: 108 families, 324 sentences. No BERT.
   - **5b, done.** The pool went through BERT once on John's PC on Dec 26, on his word, with δ = 0.05. It gives a size of 42 families (D6) and no evidence for any hypothesis.
   - **5c, sentences done (D7).** 48 fresh test families are fixed.
   - **5d, done (D8).** The rules, δ and code of the run were pinned and rehearsed on made-up data. No BERT.
6. **Done (D9).** One export of all 13 layers, the fits and the locked test, on John's PC on Dec 27, on his word.

**Cost.** One sentence variant takes about 40 KB for 13 layers. BERT is frozen, so each distinct masked sentence is run once and stored. The model download is blocked in the cloud sessions, so steps 2, 4 and 6 run on John's PC.

**What the review settled** (dot, Dec 24): H1 stays the single primary, with layer profiles secondary. The main arm uses no sense loss where evidence is missing, and equal probability moves to its own arm. C2 trains the word where the context supports it. λ_c and θ_c are fitted once over all layers. Additive against rotation waits for words with a wider spread of *α*. The locked runs in Part A stay unchanged.

**What is John's to decide**

1. **What comes next, if anything.** The 48 families are spent. The 47 held ones are still unread by any BERT model under test. John raised two ideas: whether higher layers say more about several words together, starting with pairs, and whether the depth where sense stops improving is a good place to freeze. The first has a [plan](WORD_PAIR_DEPTH_TEST.md) and a pilot, which ran on Dec 31 (section 10 there). Its real test is replaced by a [plan on unseen sentence shapes](SENTENCE_SHAPE_TRANSFER_TEST.md). The second isn't planned yet.

**Decided:** δ = 0.05 (John, Dec 25), before the pool's scores existed. 80 families, 5 per word (John, Dec 26), before any test sentence existed, then 48, 3 per word (John, Dec 27), after the reviews and before any BERT run (D7).
