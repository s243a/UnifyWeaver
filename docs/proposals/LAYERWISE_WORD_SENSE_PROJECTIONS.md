# Layer-wise word–sense projections in frozen BERT

**Theory and experimental design for UnifyWeaver · Draft for review · Part A is finished work; nothing in Part B is implemented or run**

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

The fitted *sick*/great vector is therefore almost the word *awesome*. It has kept very little of *sick*. The same happens in the *cool*/chilly run at 2 examples: all three angles are past every anchor. At 6 examples for *sick*/great, the angles stop just short of the anchor for *sick* (praise) and *green* (illness).

**This cost was invisible in our experiments.** The head was told the word and scored only that word's senses, so the training loss never penalised a sense vector for losing the word **[math]**. A test that also asks "which word?" would. This is the strongest reason to measure word identity next.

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
- **The anchor words** (*awesome*, *cold*, *ill*) as entries of their own. Without them, the collapse in A5 would still go unnoticed.
- **Other words**, one entry each (their plain direction), so that naming the word is a real test. Proposed size: 200 to 1,000 single-WordPiece words, fixed before any state is computed.

**Why share it?** With one fixed dictionary, the angle between two senses is the same at every layer. A change in $\tilde m$ from layer to layer must then come from the query and not from the ruler **[math]**. That removes, across layers, the very confound that made learned and halfway hard to compare in A4. It returns whenever two *different* dictionaries are compared, so those comparisons always show raw margin and separation side by side.

## B2. One projection per layer, one joint score

For layer ℓ = 1…12, plus layer 0 (the embedding output) as a control:

$$q_\ell=\mathrm{unit}(W_\ell h_\ell+b_\ell),\qquad P_\ell(w,s\mid h)=\frac{\exp(q_\ell\cdot t_{w,s}/\tau)}{\sum_{(w',s')}\exp(q_\ell\cdot t_{w',s'}/\tau)}$$

This one score contains everything we want to measure **[math]**:

$$P_\ell(w,s\mid h)=P_\ell(w\mid h)\;P_\ell(s\mid h,w),\qquad P_\ell(w\mid h)=\sum_{s\in S(w)}P_\ell(w,s\mid h)$$

The second factor is **exactly the head from Part A**. The finished experiments trained and tested only that factor, at ℓ = 12, with the target masked. The proposal adds the word factor, the other layers and the other inputs.

- **Same dimension is not the same space.** Both sides have 768 numbers, but that does not align them. The projection has to learn the alignment.
- **Words with more senses get a head start** in $P(w\mid h)$, because more terms are summed. We report top-1 on single entries as the main word score (B6), which has no such sum.
- **Temperature.** At τ = 0.1, a query sitting exactly on a halfway sense vector for *sick* gets only 0.91 even against its one sibling sense. With 1,000 other words 70° away it drops to 0.40. So τ needs to be smaller for the joint score. Proposed rule, using the dictionary alone: the largest τ in {0.1, 0.05, 0.025} at which a query sitting exactly on any entry gives it at least 0.9. The replication arm (B7) keeps 0.1.
- **Bare words are not neutral.** The plain direction *u* is closer to whichever sense has the nearer anchor: for *sick*, 30.2° to ill and 35.2° to great. So "no evidence" does not happen by itself, and the training has to teach it (B5).

## B3. Normalised addition and rotation

The additive construction is $t=\mathrm{unit}(u+\lambda v)$. It lies on the same arc as the rotation, at angle **[math]**

$$\theta(\lambda,\alpha)=\operatorname{atan2}(\lambda\sin\alpha,\;1+\lambda\cos\alpha),\qquad \lambda=\frac{\sin\theta}{\sin(\alpha-\theta)}\ \text{ for } 0\le\theta<\alpha$$

1. **At λ = 1 they are the same vector.** $\mathrm{unit}(u+v)$ is the halfway rotation for every *α* (unless *u* and *v* are opposite). This needs unit vectors: adding raw embeddings gives λ = ‖E[anchor]‖ / ‖E[word]‖ instead.
2. **For one word there is no difference inside the arc.** Any *θ* between 0 and *α* has a matching λ. The two can only be told apart by **sharing** one number across words with different *α*.
3. **Sharing λ is not sharing θ.** With λ = 1, the angle is 30.3° for *wicked* and 35.2° for *sick*. With a shared *θ*, both get the same angle.
4. **Addition cannot pass the anchor.** With λ ≥ 0 the vector approaches *v* but never goes beyond it. Rotation can. Every anchored angle in the A5 table is at or past its anchor, so the additive form cannot reproduce that fit.

**How visible would the difference be?** At λ = 1, the best single *θ* per concept misses the additive angles by at most 2.5° for praise, 0.6° for cold temperature and 4.4° for illness **[math]**. That is small next to a 39° gap between senses. With the present words the two forms are almost the same construction, unless the fit wants to leave the arc. A fair comparison needs concept words with a wide spread of *α*, picked from the input table alone before any state is seen.

| Dictionary | One number per concept | Purpose |
|---|---|---|
| **Halfway** (main) | none | Fixed; λ = 1 and θ = α/2 at once |
| **Additive** | λ_c ≥ 0, starts at 1 | Construction comparison |
| **Rotation** | θ_c, starts at half the mean *α* | Construction comparison |
| **Word only** | none | Control: words but no senses |
| **Anchor** | none | Control: senses but few words |
| **Free keys** | a free vector per sense entry *and layer*; other words stay fixed | Reference: what each layer can give without a shared, structured dictionary |

λ_c and θ_c are fitted **once, jointly over all layers**, with equal weight per layer. Fitting them per layer would give 13 dictionaries. We report each layer's gradient on them, to show whether a few layers dominate.

## B4. Six input conditions

Drawn afresh for each sentence in each epoch, from a locked seed:

| | Input | Share | Hidden | Word loss | Sense loss |
|---|---|---|---|---|---|
| C1 | Whole sentence intact | 50% | nothing | on | on |
| C2 | Target masked, context intact | 15% | the target | off | on, given the word |
| C3 | Random single tokens masked | 10% | about 15% of context WordPieces | on | evidence rule |
| C4 | Random whole words masked | 10% | every piece of chosen words, about 15% of context WordPieces | on | evidence rule |
| C5 | Random phrase or idiom masked | 10% | one marked phrase, so the length varies | on | evidence rule |
| C6 | Target intact, all context masked | 5% | every context token | on | no-evidence target |

The target stays visible in C3 to C6. If it is part of the idiom, only the rest of the idiom is masked. These shares are a starting proposal, not known to be optimal.

**The control is 100% C1**, with the same splits, sentence order, starting weights, number of epochs, batches and stopping rule. Both arms see each sentence once per epoch.

**What the current sentences can't support yet.** Our corpus has short sentences: a median of 11 tokens, counting punctuation (simple split, not BERT's tokenizer). Fifteen percent of the context is then one or two tokens. C3 and C4 also differ only where a context word splits into several WordPieces, which everyday words rarely do. So before writing the new corpus, we would count split words, and either add longer sentences with less common words or report C3 and C4 as one condition.

## B5. Don't demand an answer the input doesn't contain

Training on the original label when masking has removed the clue would teach guessing.

1. **Mark the clues first.** Both blind reviewers mark, in every sentence, each span that is enough on its own to settle the sense, and the phrases usable for C5. The marks are frozen with the corpus, before any state is computed.
2. **Evidence rule for C3 to C5.** If at least one sufficient clue is still visible, the gold sense is the target. If none is, use the no-evidence target.
3. **No-evidence target:** equal probability for the word's senses. The word loss stays on, because the word is visible. As a sensitivity check, one arm simply switches the sense loss off.
4. **C2 has no word loss.** The word is hidden, so its identity isn't in the input. Its rank is reported beside that of BERT's own masked-word prediction.

"Every sufficient clue is gone" is a human-style judgement, not proof that no evidence is left. Those rows are therefore scored separately and never counted as errors against the original label.

The loss per sentence is word cross-entropy plus sense cross-entropy, each switched as above. With both on, this equals the joint cross-entropy of B2 **[math]**.

## B6. Four kinds of score, never merged

| Score | Definition | What it answers |
|---|---|---|
| **Word identity** | The top entry in the whole dictionary belongs to the right word | Which word is it? |
| **Sense given the word** | The top entry among the right word's senses is the right sense, ties shared | Which sense, if we know the word? (Part A's score) |
| **Joint** | The top entry in the whole dictionary is exactly the right word and sense | Do we get both at once? |
| **Angles** | Raw margin *m*, separation, $\tilde m$, and the plain angle to the gold entry | Where does the query sit? |

With these definitions, **joint is right exactly when word and sense are both right**, ties aside **[math]**: if the top entry has the right word, it is also the best of that word's senses. So joint can never exceed either score, and comparing it with their product shows whether word errors and sense errors fall on the same sentences.

Reported beside them:

- Word identity separately for **words seen in training and words never seen**. A large projection can memorise a few target words; it can't do that for unseen ones.
- Log loss, calibration, and accuracy at matched coverage.
- For no-evidence rows: the spread of the sense probabilities and how often the head abstains.
- Angles against the dictionary and against training-only centroids in **separate** tables. Rules from the earlier runs stay: at least 5° between senses, $|m|$ never above the separation, and missing values shown as missing.
- For the dictionary itself: each entry's nearest neighbour from another word.

Each trained projection is tested on all six conditions separately, with test masks fixed in advance. C3 and C4 are also tested at 30% and 50%, which training never uses.

**What each condition should show**

| Test input | Word | Sense given word |
|---|---|---|
| C1 intact | available | available; **the main comparison** |
| C2 target masked | only guessable from context | available from context; links to Part A |
| C3–C5, clue visible | available | available, with less context |
| C3–C5, clue gone | available | uncertain is the right answer |
| C6 context masked | available | **negative control:** chance level. Anything better points to a leak, for example from position or sentence length |
| Layer 0, any | available if visible | **negative control:** no context has been mixed in, only position |

## B7. Hypotheses and decision rules

All **[hyp]**. Nothing here is evidence yet.

| | Prediction | It fails if |
|---|---|---|
| **H1, primary** | Mixed training improves joint accuracy on partly masked sentences (C3–C5, clue visible, 15%) without a meaningful loss on intact ones | Either half fails (rule below) |
| **H2** | Sense given the word is at chance at layer 0 and improves with depth. The last layer is not the best | Layer 0 beats chance, or the last layer is best |
| **H3** | Word identity on intact input is high from layer 0 and stays usable throughout | It falls sharply in some layers |
| **H4** | One shared dictionary costs little against free keys at each layer | Free keys are clearly better at most layers |
| **H5** | With the word loss on, the fitted angles move back inside the arc. In one extra arm without it, they pass the anchor as in A5 and word identity suffers | Angles stay past the anchor, or word identity is unaffected |
| **H6** | Additive and rotation dictionaries perform equivalently once the fit is inside the arc | Their difference leaves a preset equivalence band |
| **H7** | On C6, intact-only training is overconfident about the sense and mixed training is not | Both are equally calibrated |

**Primary rule (H1).** Halfway dictionary. Average each score over layers 1 to 12, so that no layer is picked after the fact. Mixed minus intact-only, paired by sentence family, 10,000 bootstrap draws over families. H1 is supported only if **both** hold:

1. On C1, the lower 95% bound for joint accuracy is above −δ.
2. On C3–C5 with a clue visible, the lower 95% bound for joint accuracy is above 0.

Per-layer curves are descriptive and get simultaneous bands, since 12 layers give 12 chances to be lucky. H2 to H7 are secondary and cannot rescue H1.

**This needs more sentences than we have.** Rough number of independent test families for the first half (80% power, no true difference), by the spread of the per-family difference:

| Spread (SD) | δ = 0.03 | δ = 0.05 | δ = 0.10 |
|---|---|---|---|
| 0.2 | 349 | 126 | 32 |
| 0.3 | 785 | 283 | 71 |

Our crossed set has 21 and 23 usable families, and its scores have already been seen. H1 needs a fresh locked test set. δ is set from development data, before that set is scored.

**Replication check.** At layer 12, with C2 only, the Part A inventory, τ = 0.1 and the Part A splits, the new code must reproduce locked run v1's receipt. If it doesn't, stop.

**Other controls.** Raw per-layer states against training centroids, with no projection. BERT's own word-prediction head applied to each layer. A low-rank projection, to see how much capacity matters. Several optimizer seeds, averaged within a family and never counted as extra data.

## B8. Kept for later: rotating toward real usage

Would the average contextual state of a sense be a better direction than a single anchor word? This is a good question, and Part A does not answer it. It needs three things first:

- a map from the contextual space into the dictionary's space, fitted without the sense labels being tested;
- centroids from training sentences only. With two examples such a centroid is very noisy, and with none it doesn't exist, whereas an anchor is always available;
- one declared source layer, so that the dictionary stays common to all layers.

It would then be a seventh dictionary in the B3 table, reported as exploratory.

---

# Related work

| Work | What it does | What it shares with this proposal | What differs here |
|---|---|---|---|
| [**SenseBERT**](https://aclanthology.org/2020.acl-main.423/) (Levine et al., ACL 2020) | Pre-trains BERT to predict masked words *and* their WordNet supersenses. Adds a supersense vector to the word's input embedding: $(W+SM)x+p$ | Joint word and sense targets; adding a category vector to a word vector | It trains the model itself. Its 45 supersenses are broad categories (26 noun, 15 verb, 3 adjective, 1 adverb), so *sick*/great and *sick*/ill may not separate well. The sum is not normalised |
| [**LMMS Reloaded**](https://orca.cardiff.ac.uk/id/eprint/148612/1/AIJ___LMMS_Extension_Jose.pdf) (Loureiro, Jorge and Camacho-Collados, *Artificial Intelligence*, 2022) | Builds sense embeddings as averages of contextual states, pooled across layers with weights from probing | Sense information by layer; sense vectors in one table | Its vectors come from annotated usage; ours are built from two word embeddings. It pools the layers into one vector; we keep a readout for each |
| [**Tuned Lens**](https://arxiv.org/abs/2303.08112) (Belrose et al., 2023) | Learns one affine map per layer of a frozen model, so each layer can be read as a word prediction | Frozen model, one affine map per layer, one shared output table | It predicts words only. It is trained to match the model's own final prediction, not labels, and tested on autoregressive models that normalise before each block. BERT normalises after, and is not covered |

What these papers already tell us **[lit]**:

- **The last layer is probably the wrong place to look.** LMMS Reloaded finds that the last layer is never the best one, for disambiguation or for sense matching. For `bert-base-uncased` the second-to-last was best for disambiguation (F1 73.0 against 71.9) and the eighth from the end for matching. All of Part A used the last layer.
- **Trained readouts can learn things the model doesn't use.** Tuned Lens avoids labels partly for this reason. We train on labels, so our claims are about what can be *recovered* from a layer.

Closest other work:

- [Coenen et al., 2019](https://arxiv.org/abs/1906.02715) use nearest sense centroids on BERT-base and train a linear sense projection, mainly at the last layer.
- [Vijayakumar et al., 2024](https://arxiv.org/abs/2409.14097) probe senses of ambiguous words in each layer's parts and find that results depend on context length and word position.
- [Choi, 2023](https://arxiv.org/abs/2310.05115) selects sense-relevant dimensions layer by layer with BERT frozen.
- [AutoExtend](https://aclanthology.org/P15-1173/) (Rothe and Schütze, 2015) and [SW2V](https://arxiv.org/abs/1612.02703) (Mancini et al., 2017) put words and senses in one space. In AutoExtend a word is the *sum* of its senses' vectors.
- [Hewitt and Liang, 2019](https://arxiv.org/abs/1909.03368) show why a strong probe needs a memorisation control. B6 uses unseen words for this.

**Novelty.** The parts are known. In a short literature search we did not find the combination: per-layer projections of a frozen model into one fixed, geometrically built word–sense dictionary. That is not proof that nobody has done it.

---

# Before anything runs

**BERT and heavy masking.** BERT was pre-trained with 15% of positions selected, and 80% of those replaced by `[MASK]` ([Devlin et al.](https://arxiv.org/abs/1810.04805)) **[lit]**. C6 and the 50% tests are far outside that, so poor results there may reflect unfamiliar input rather than missing information.

**Data.** Made-up or public text only. New families must not repeat any Part A sentence. The two blind reviews from different model families stay, with clue and phrase marks added.

**Order of work.** Each step waits for the one before it, and none has started.

1. Review of this document, then John's go-ahead.
2. Dictionary check on the input table only: word list, *α* spread, nearest neighbours, τ. Count of split words in the corpus.
3. Code and tests on synthetic data and a tiny random BERT.
4. Replication check at layer 12.
5. New corpus, blind reviews, then freeze and lock the rules, including δ and the sample size.
6. One export of all 13 layers, the fits and the locked test.

**Cost.** One sentence variant takes about 40 KB for 13 layers. BERT is frozen, so each distinct masked sentence is run once and stored. The model download is blocked in the cloud sessions, so steps 2, 4 and 6 need John's PC.

**Questions for review**

1. Is H1, averaged over layers 1 to 12, the right single primary? Or should the primary be about the sense readout by depth (H2)?
2. Equal probability as the no-evidence target, or no sense loss at all?
3. Should C2 keep the word loss off?
4. Is one joint fit of λ_c and θ_c over all layers the right meaning of a "common" dictionary?
5. Are 200 to 1,000 other words enough for word identity, and where should their sentences come from?
6. Given B3, is additive against rotation worth running with the present words, or only after widening the spread of *α*?
