# Substitution frames: testing word senses with the context held fixed

**Proposal for UnifyWeaver · Draft, not implemented or run**

**Recommendation:** Build a new corpus in which every sentence frame from the observed-sense experiment is filled with several different words: the true word, `[MASK]`, a synonym of the frame's sense, a synonym of the word's *other* sense, an opposite that still fits, and a word that makes no sense there. Compare those fills **within the same frame**, so that topic and register cancel exactly and only the word in the slot changes. Keep #4579's corpus and gates as they are; this is a separate, predeclared test.

## Why

The [observed-sense run (#4579, results at `c30c7e1`)](https://github.com/s243a/UnifyWeaver/blob/c30c7e1/examples/observed_word_sense/results/observed_sense_bert_base.json) found that BERT's last-layer state at the masked slot clustered every sense perfectly (token readout, masked arm `a`: macro ARI 1.00, held-out accuracy 99.4%). Three things in the same run suggest the corpus made that easy:

1. **The two senses of each word come from different topics.** *sick/ill* templates mention doctors, flu and bed; *sick/great* templates mention concerts, tricks and shoes. A vector that holds only context can separate those without knowing anything about the word.
2. **Register is unbalanced.** *sick/great* is casual only; *cool/chilly* is 36 formal to 4 casual and *cool/excellent* 8 formal to 32 casual. Within the formal register alone, the masked token arm separates *cool*'s senses with ARI **0.19**, against 1.00 for the present word and the midpoint. That suggests register or topic may be confounded with sense; it doesn't establish how much of the overall score register caused, and a within-register failure isn't by itself proof of register causation.
3. **The concept comparison is thin.** Q3 compares each sense with the anchors *awesome* and *cold*, which have their own 10 templates, disjoint from the target words'. Only ten frames per anchor carry that comparison, and they differ from the targets' frames in topic too.

Each template also contributes four near-duplicate sentences (one filler word changes), so the effective sample is about ten frames per sense, not forty sentences.

## 1. The design: fill each frame several ways

A **frame** is one existing template with one filler, such as *"the doctor said he was too ___ to travel abroad."* Each frame is filled with every role below. Two IDs are kept for every sentence:

- the **frame ID** (template plus filler), used for exact within-frame comparisons;
- the **family ID**, the original template. All four filler variants of a template and all their substitutions share it, and matched cross-sense templates built from one another are grouped into one family. Families, not frames or sentences, are the unit for splits and bootstrap resampling: eight templates are eight independent families, not thirty-two.

| Role | Fill in a *sick/ill* frame | Fill in a *sick/great* frame | Question it answers |
|---|---|---|---|
| True word | *sick* | *sick* | The reference vector, as in #4579 |
| Mask | `[MASK]` | `[MASK]` | What the context alone implies |
| Same-sense synonym | *ill* | *awesome*, *amazing* | Does a word with the frame's meaning land near the true word? |
| Other-sense synonym | *awesome*, *amazing* | *ill* | Same frame, wrong meaning: does the vector move away? |
| Opposite that fits | *healthy*, *fine* | *terrible*, *lame* | Fits the grammar, reverses the meaning |
| Misfit | *purple*, *wooden* | *purple*, *wooden* | Grammatical, but makes no sense in context |

For *cool*, the same-sense and other-sense synonyms swap between *cold/chilly/icy* and *awesome/amazing*, and the opposites are *warm/hot* (for *chilly*) and *terrible/lame* (for *excellent*).

### How *ill* is used

*ill* is the same-sense synonym in *sick/ill* frames and the other-sense synonym in *sick/great* frames:

- *"she was **ill** for most of the week and missed her classes."* (same sense, natural)
- *"the doctor said he was too **ill** to travel abroad."* (same sense, natural)
- *"several workers were **ill** with the flu last winter."* (same sense, natural)
- *"ugh i'm so **ill** today lol, staying in with soup."* (same sense, but *so ill* reads oddly in casual speech; acceptability label "odd")
- *"that concert was so **ill** lol."* (other sense: the vector should move away from *sick*-as-great)
- *"dude your new bike is **ill**!"* (other sense, with a catch, below)
- *"she landed a **ill** kickflip at the skate park."* (excluded: wrong article, and *ill* rarely goes before a noun)

**The catch:** *ill* has its own slang praise sense (*"that beat is ill"*), much like *sick*. In casual *sick/great* frames, *ill* may be read as praise, so it is not a clean other-sense synonym there. It is tagged `polysemous` and kept out of the primary test. Where human review finds that a frame forces one reading (*"several workers were ill with the flu"*), *ill* can feed a **separately declared polysemous arm**, fixed before the run, never pooled into the primary afterwards.

## 2. Word lists

Every fill must be one WordPiece in the pinned tokenizer (`bert-base-uncased`, revision `86b5e0934494bd15c9632b12f734a8a67f723594`), so that "the vector for the word" is one row. Checked with that tokenizer:

| Group | One WordPiece | Split (excluded) |
|---|---|---|
| ill: synonyms | ill, poorly | unwell, ailing, feverish, nauseous, sickly |
| ill: opposites | healthy, well, fine, fit, better, recovered | — |
| great: synonyms | awesome, amazing, great, incredible, fantastic, epic, lit, fire | rad, dope |
| great: opposites | terrible, awful, lame, boring, bad, trash | mediocre |
| chilly: synonyms | cold, chilly, freezing, brisk, icy | frosty, nippy |
| chilly: opposites | warm, hot, mild, humid | balmy |
| misfits | purple, wooden, square, triangular, metallic, plastic | — |

### Near-synonyms of *ill*: a graded ladder (John's list)

John suggested a wider set of "sort of" synonyms for the illness sense. They are not interchangeable with *ill*: they fall into groups that may sit at different distances from it, which could turn a yes/no synonym test into a graded one. The groups below are a working sort, not an assumed ranking: their order is exploratory, and the groups are only used once independent human review has confirmed them. Nothing is gated on a ladder order.

| Group | One WordPiece | Split | Phrase |
|---|---|---|---|
| Core synonyms | ill | unwell (un+##well) | *under the weather*, *not her best* |
| Symptoms | weak, sore, dizzy, coughing | nauseous, feverish, fevered, rashy | — |
| Cause or spread | infected | contagious, diseased | — |
| Suffering, general | suffering | — | — |
| Emotional distress (a nearby, different sense) | troubled, stressed, bothered, disturbed | unsettled | — |

Notes on the list:

- **Spellings.** *feavered* and *contageous* become *fevered* and *contagious*; *rashed* is not standard English, so *rashy* (or the phrase *broke out in a rash*) stands in.
- **Part of speech.** *coughing* and *suffering* are verb forms. They fit predicative frames (*"she was coughing for most of the week"*) but are tagged `verb_form`, since a part-of-speech change alone can move the vector.
- **Fit to people.** *diseased* is mostly said of organs, plants or animals, so it is likely to get `odd` labels in many frames.
- ***contagious* is often said with negation or degree.** John points out that people are often called contagious in the reverse direction: *"she's no longer contagious"*, *"he isn't contagious anymore"*, *"you're less contagious by the end of the week"*. How often that holds is a corpus question this proposal doesn't answer, so it is stated as an observation, not a frequency claim. *contagious* belongs to the illness concept, while frames like these are about recovering. It gets its own small set of **negation and time-course frames**, filled with *contagious*, *ill*, *sick*, *infected*, *healthy* and *well*:
  - *"by friday she was no longer ___ and went back to work."*
  - *"the doctor said he isn't ___ anymore, so he can see visitors."*
  - *"you're most ___ in the first few days."*

  These ask whether the slot's vector follows the meaning of the whole phrase (*no longer contagious* is close to *recovering*) or only the word (*contagious* close to *ill*). They are exploratory: context-trained models often handle negation poorly, so the result is reported, not gated. In the ordinary positive frames, *contagious* is likely to get `odd` labels.
- **The distress group is a second meaning, not a synonym.** *troubled*, *stressed*, *bothered* and *disturbed* describe emotional rather than physical states. In *sick/ill* frames they test whether the vector separates physical illness from a neighbouring meaning; in *sick/great* frames they are close to misfits.
- **Split words and phrases.** The best synonym, *unwell*, is two WordPieces, and the idioms are several words. They go in a secondary readout: the mean of the slot's last-layer piece vectors, normalised once after averaging. It records each fill's exact span, piece count and the shift in the other tokens' positions. Its scores are reported separately and never pooled with single-piece fills, because averaged sub-word vectors differ systematically from single-piece ones. They never feed the primary test.

**The illness primary may be empty.** *ill* is the only clean single-piece core synonym, but it is excluded from the primary as polysemous, and *poorly* is mostly an adverb, not an automatic substitute. Words with another common sense (*ill*, *lit*, *fire*, *fine*, *well*, *fit*, *better*) are tagged `polysemous` and kept out of the primary test. Section 5's eligibility rule decides whether *sick*'s illness side can be tested at all. The final lists are fixed before the run.

## 3. Corpus rules

- **Adjectives only** in the primary roles, so the test separates meaning from part of speech. An optional extra role with a noun in the slot (*refrigerator*, *seven*) shows how much of a shift is grammar alone.
- **Article-invariant, predicative frames for the primary.** The primary uses only frames where the word follows *was*, *is* or *felt* and no article depends on it. Changing *a* to *an* changes more than the target slot, so frames with *a ___ X* or *an ___ X* go only into secondary sets, with the article matched to each fill.
- **Both registers for both senses.** Add casual *ill* frames and formal *great* frames, and formal *excellent* and casual *chilly* frames for *cool*, so every word and sense has at least 8 frames in each register.
- **Topic-neutral frames as a separate set.** Frames that fit both senses (*"honestly, the whole thing was pretty ___."*), extending #4579's eight matched frames, carry no topic cue. They are ambiguous by design, so they form their own set and stay out of the primary.
- **Human labels, two of them, blind to role.** Before any vectors are computed, a person labels every filled sentence for **fit** (`natural`, `odd`, `nonsense`) and, separately, for **reading**: which meaning the slot word actually has in that sentence. The reviewer doesn't see the role the word was proposed for. These labels, not BERT's own probabilities, decide fit and sense. Using BERT's probabilities to define them and then testing BERT's vectors would be circular.
- **Support table before vectors.** After labelling, the surviving family counts by word × sense × register (complete contrasts only, see §5) are published and reviewed before the GPU run.

## 4. What to measure

All readouts are taken at the target slot (token readout), last layer, unit-normalised, as in #4579. The pooled readout is reported beside them.

### S1. Within-frame preference (primary)

In each family f, with v(f, w) the vector for fill w:

$$
\Delta_f = \cos\big(v(f,\text{true}),\, v(f,\text{same-sense})\big) - \cos\big(v(f,\text{true}),\, v(f,\text{other-sense})\big)
$$

averaged over the role's non-polysemous words. The frame is identical on both sides, so topic, register and position cancel. The prediction is Δ > 0. Reported per word, per sense and per register.

**Readout: the present token.** The primary uses the present-word arm. A midpoint shares the same masked vector across every fill of a frame, which pulls all candidates toward one direction and makes changes in similarity harder to read. The midpoint, mask and pooled readouts are secondary.

**Static lexical baseline.** The same Δ is computed from BERT's frozen input token embeddings, which ignore context entirely. Beating random-weight BERT alone doesn't separate contextual meaning from learned word-to-word similarity; this baseline does.

### S1b. Crossed contrast across two contexts (secondary)

Keep the true word and the two candidate words fixed, and take two same-register frames that favour different senses (for example an illness frame and a praise frame, both casual). In each frame compute

$$
C_f = \cos\big(v(f,\text{true}),\, v(f,\text{illness candidate})\big) - \cos\big(v(f,\text{true}),\, v(f,\text{praise candidate})\big)
$$

and report C(illness frame) − C(praise frame). Static word geometry gives exactly zero, so any nonzero value is the context changing the representation. Also reported: whether the preferred candidate actually reverses between the two frames. This still needs the reading and fit labels, since plausibility alone can drive a reversal.

### S2. Clustering by meaning group

Pool every fill of one target word's frames and cluster them, k = number of meaning groups (the two senses' meanings, opposites, misfits). Score with ARI against those groups. A vector that only encoded the frame would group fills by frame, not meaning; ARI against frame identity is reported too.

### S3. Displacement from the mask

For each fill, `cos(v(f, mask), v(f, w))`: how far the word pulls the slot away from what the context implies. The prediction is that `natural` fills stay closer than `nonsense` ones. BERT's own fit score, the probability its pretrained prediction head gives the fill at the masked slot (`BertForMaskedLM`), is reported as a second view and compared with the human labels, never used to define them.

### Opposites

Opposites appear in the same contexts as the words they oppose, so context-trained models often give them high similarity. Whether *terrible* sits nearer *sick*-as-great than *amazing* does is reported as a finding, not gated.

## 5. Predeclared tests (draft; lock before the run)

- **Eligibility.** A frame counts for the primary only if it has a complete contrast: the true word, at least one same-sense fill and at least one rival (other-sense) fill, all labelled `natural` with the intended reading, single-piece and non-polysemous. A word and sense with too few eligible families is declared **untestable**, not failed, and is not rescued afterwards by relaxing the rule. *cool* can carry the primary on its own if *sick*'s illness side is untestable.
- **Primary.** S1, token readout, present arm, on eligible frames: Δ > 0 for each testable word (*sick*, *cool*), each with the 95% family-bootstrap interval above 0, **and** the trained model's Δ minus the mean of the three random-weight copies' Δ above 0 with its paired interval above 0 (the same draws for every model, as in #4579). The static input-embedding baseline is reported beside it.
- **Register check.** The primary is also computed within each register that has at least 8 eligible families for both senses. If it holds overall but fails within a register, that is reported as a possible register confound, not as proof of one.
- **Secondary, reported only.** S1b crossed contrast; S2 ARI against meaning and against frame; S3 by fit label; the opposites; the separately declared polysemous arm; the averaged-pieces readout; the illness ladder; the negation and time-course frames; the topic-neutral set; the noun-slot control; the masked, midpoint and pooled arms.
- **No swaps.** If the primary fails, no other readout or arm is substituted for it.

## 6. Relation to other work

- **#4579** keeps its corpus, gates and results unchanged. This corpus is new and is reported separately.
- **#4583** (masked-context sense mapping) needs a fresh, human-checked corpus split by template family, and its third claim needs sentence pairs ranked by meaning. These families can serve both: the same-sense and other-sense fills are ready-made positive and distractor pairs. For that reuse, identical masked text with the same known word must never carry two contradictory gold labels, overlapping families stay in one split, and #4583's ranking set is locked independently. Different unmasked substitutions stay useful here even where #4583's masked gate ought to abstain.
- **#4578**'s concept map (praise anchored by *awesome*, cold temperature by *cold*) supplies the synonym groups' concepts.

## 7. First slice

1. Extend `examples/observed_word_sense/corpus.py` with a frame builder that takes each template and the word lists and emits every filled sentence with its frame ID, family ID, role, register and polysemy tags.
2. Write the labelling sheet (one row per filled sentence, no vectors, no role shown) for the human fit and reading pass.
3. Publish the support table (eligible families by word × sense × register) for review before any vectors.
4. CPU unit tests: every primary fill is one WordPiece; primary frames are predicative and article-invariant; no family is split across train and test; frame text is identical across a frame's fills except at the slot; identical masked text with the same word never has two gold labels; no gold, fit or reading label is an input to any vector.
5. One pinned GPU run on John's PC with the trained model and the three random-weight copies. A few hundred sentences, about a minute, as before.

The deliverable is not a better ARI. It is evidence, with topic and register held fixed, on whether the slot's vector follows the word's meaning or just its frame.
