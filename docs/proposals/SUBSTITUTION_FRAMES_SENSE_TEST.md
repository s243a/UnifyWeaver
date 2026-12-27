# Does the word itself carry its sense? A visible-word test for *sick* and *cool*

**UnifyWeaver · Main test done. The sentence table and the rules were frozen before any vector, and the frozen sentences were run through BERT once. Results are in §8.**

**Question.** When BERT can see the word *cool*, does the word's own vector move toward *cold* in a temperature sentence and toward *awesome* in a praise sentence, with topic and tone held the same? And does seeing the word add anything beyond what the rest of the sentence already gives away?

**Recommendation.** Compare natural sentence pairs. Keep word swaps, the first version of this proposal, as a second check. Run it as a small untrained readout with a runner, sentences and claims of its own, apart from the layer-wise work ([#4606](https://github.com/s243a/UnifyWeaver/pull/4606)).

## 1. What is already known, and what isn't

| Work | What it tells us | What it leaves open |
|---|---|---|
| Observed senses ([#4579](https://github.com/s243a/UnifyWeaver/blob/1558785/examples/observed_word_sense/README.md)), last layer, target token | With the word visible, the contrast toward the right anchor is +0.27 for *cool* and +0.11 for *sick*. With the word masked it is +0.12 and +0.17. Random-weight copies stay near 0. | The two senses' sentences come from different topics, and register is unbalanced. |
| Masked-context mapping ([#4591](https://github.com/s243a/UnifyWeaver/pull/4591), [#4598](https://github.com/s243a/UnifyWeaver/pull/4598), [#4600](https://github.com/s243a/UnifyWeaver/pull/4600)) | Context alone, with topic crossed, is enough for a trained head to pick the sense. | The word is always hidden. |
| Layer-wise projections ([#4605](https://github.com/s243a/UnifyWeaver/pull/4605), [#4606](https://github.com/s243a/UnifyWeaver/pull/4606)) | Will read word and sense from every layer through trained projections. | Says what can be trained out of a layer, not where the raw vector already sits. |

So the open question is narrow: the visible word, no training, same topic and tone. In #4579 seeing the word helped *cool* and not *sick*, so the answer may differ by word.

## 2. Why swaps are no longer the main test

The first version filled one sentence with several words (true word, synonym, rival, opposite, misfit). Its rule was that the rival, a word for the *other* sense, must sound natural in the same sentence. A trial on Dec 25 tried this on 24 topics per word: 812 filled sentences, labelled blind to role by Claude reviewers, one pass, no vectors. All of it is kept in [`trial_swaps_v0.jsonl`](../../examples/visible_word_sense/trial_swaps_v0.jsonl).

| Rival word | Topics that work in both sentences, best of two attempts |
|---|---|
| *cool* against *cold* | 8 of 24 |
| *cool* against *chilly* | 4 of 24 |
| *sick* against *ill*, *dizzy* or *weak* | 0 of 24 for each |

The clue that makes the word mean praise is what makes the rival odd:

- *"the lake trip was so **cool**, and we even saw a moose."* is natural. With ***cold*** it is odd.
- *"our goalie was so **sick** in the final, and nobody could believe those saves."* is natural. With ***dizzy*** the saves contradict it. With ***ill*** people hear the slang praise sense again.

A better synonym for *ill* would not fix this. Under the old rule *sick* is untestable, and *cool* falls well short. The old test is therefore withdrawn before any vector was computed. What follows is a new hypothesis, not a rescue of the old one.

## 3. The main test

### Sentences

A **family** is one sentence opening with two endings. Everything up to and including the word is identical: same subject, same verb, same position, same casual opener. Only the ending differs, and only the ending settles the sense.

| Word | Shared opening | Literal ending | Praise ending |
|---|---|---|---|
| *cool* | *"ngl, the cave was so **cool**,"* | *"it felt great after that hot walk."* | *"the walls were full of crystals."* |
| *sick* | *"omg, the dj was so **sick** on friday,"* | *"they sent her home early."* | *"nobody left the dance floor."* |

The table is [`pairs_v3.py`](../../examples/visible_word_sense/pairs_v3.py): 28 new families per word, 112 sentences. None repeats a sentence context from the 1,764 sentences of the earlier corpora, ranking set and crossed sets, or from version 1.

A free check comes with this design: before the first BERT layer, word and position are the same in both sentences, so the visible and the masked shift must both be exactly 0 at layer 0. The export has to assert that, along with identical token ids up to and including the target.

**Reference sentences** put a literal and a praise word into the same neutral frames, so that the frame cancels:

| Word | Frame | Main pair | Check pair |
|---|---|---|---|
| *cool* | *"the water looked ___."* | *cold*, *awesome* | *chilly*, *amazing* |
| *sick* | *"my brother felt ___ today."* | *ill*, *awesome* | *dizzy*, *amazing* |

In frames about how a person felt, *ill* reads as illness, which it doesn't in praise sentences. So its slang sense is no longer in the way. *dizzy* is a symptom, not a synonym, so the check pair is a related concept only.

### Score

For one model and one layer, every state is the vector at the target token, scaled to length 1. *R*<sub>lit</sub> and *R*<sub>praise</sub> are the averages of the reference word's states over the kept frames, scaled to length 1. They are computed within each model and layer, once, and used for both sentences of every family and for the masked arm.

$$
s(x)=x\cdot R_{\text{lit}}-x\cdot R_{\text{praise}},\qquad
\text{shift}_f=s(x_{f,\text{literal}})-s(x_{f,\text{praise}})
$$

The prediction is shift > 0. The same word stands in both sentences, so any fixed similarity between *cool* and *cold* cancels.

Three numbers are always shown together, averaged over families with equal weight:

1. **Visible shift:** the word is in the sentence.
2. **Masked shift:** the same sentences with `[MASK]` in its place, against the same references.
3. **Added by the word:** visible minus masked, paired by family.

A visible shift alone shows that the vector moved with the sense. It doesn't show that seeing the word helped, since context alone may move it as far.

### Decision rules

Frozen on Dec 25 with the table in [`freeze_v1.json`](../../examples/visible_word_sense/results/freeze_v1.json) (`locked_sha256` 4d562c73…), before any vector. A runner must rebuild and verify that file first.

- **Families.** Only register-matched families of `pairs_v3` that pass both designated reviews, Claude and Gemini: **21 for *cool* and 27 for *sick***. Each has its own scene, so each is its own bootstrap group. Fewer than 16 for a word means that word is **untestable**, not failed. The table isn't revised again to reach 16.
- **Layer.** Layer 12, the last, as in #4579 and #4600. Every other layer is a descriptive profile. No layer is picked after the fact, and raw sizes aren't compared across layers.
- **Primary, for each word on its own:** the visible shift is supported if its 95% family-bootstrap interval is above 0 **and** so is its paired difference from the mean of three random-weight copies.
- **Added by the word** is always reported, with its paired interval. It is read as a confirmed result only if the primary holds and the interval is above 0. An interval below 0 is reported as the word pulling against context. If the primary fails, either direction is descriptive.
- **Random-weight copies:** three, seeds 0, 1 and 2 as in #4579, with the same architecture and tokenizer. Each uses its own references.
- *sick* and *cool* are never pooled, and one never stands in for the other. "Both words" is claimed only if both pass.
- Bootstrap: 10,000 draws over families, seed 20261228, the same draws for every model and arm.
- **Reported only:** the check references, version 1's broad pairs (§6), each reference word's own cosine, the layer profile and the pooled sentence readout.
- **No swaps of outcome.** If the primary fails, nothing in the second check or the exploratory list replaces it.

## 4. Second check: word swaps, with control words

Swaps ask something the pairs can't: in *the same sentence*, does the true word sit nearer to a word that shares its current sense? They stay, under four conditions:

1. The true word's sentences must be natural and unambiguous. The swapped-in word may sound odd, but must still be read in its intended sense.
2. Every swap has a **control word**: not of the sense, but matched on reading, register, part of speech and on *how much odder it gets* from the literal sentence to the praise one. Labels are blind and the tolerance is fixed beforehand. For *sick*, *dizzy* is set against feelings such as *stressed* and *bothered*. For *cool*, *cold* is set against words such as *damp* or *quiet*.
3. The score is the literal-to-praise shift in cos(true, sense word) minus the same shift in cos(true, control word), with both raw shifts and the oddness balance beside it. A positive result means sense-related movement beyond matched words that lack the sense, and no more than that.
4. Without enough matched controls the check is untestable. The rule isn't relaxed again.

Its table is written only after the main families are fixed, on new text, and no word is chosen on BERT similarity.

## 5. Exploratory: John's word list

Reported, never gated, and only if it is cheap to add to the same export.

| Group | Words | What it could show |
|---|---|---|
| Illness and symptoms | *ill, weak, sore, dizzy, coughing, infected*; split into pieces: *unwell, nauseous, feverish, contagious, diseased* | Whether *sick*/ill sits closer to some than to others. The order is not assumed |
| Emotional distress | *troubled, stressed, bothered, disturbed*; split: *unsettled* | A nearby, different meaning. Also the source of control words in §4 |
| Opposites | *healthy, warm, terrible* | Opposites share contexts, so they may come out close. That would be a finding, not a failure |
| Misfits | *purple, wooden* | How far a word that makes no sense moves the vector |

Split words use the average of their pieces, scaled once, and are never pooled with single-piece words.

***contagious*** is often said with negation, about the end of an illness: *"she's no longer contagious"*, *"you're less contagious by the end of the week"*. This is John's observation, not a counted frequency. It suggests a small set of frames, such as *"by friday she was no longer ___ and went back to work."*, that ask whether the vector follows the whole phrase or only the word.

## 6. The labelled table

Blind passes label reading and naturalness with the word visible, and register with the word masked. A family passes if both sentences are natural and read as intended. It is register-matched if both contexts are casual or neither is. A reference frame is kept only if its main and its check sentences all pass.

| Table | Word | Families | Pass | Register-matched | Kept reference frames |
|---|---|---|---|---|---|
| **Version 3, the main test, both reviews** | *cool* | 28 | 21 | 21 | 8 of 8 |
| | *sick* | 28 | 27 | 27 | 8 of 8 |
| Version 1, descriptive, one review | *cool* | 28 | 26 | 23 | 7 of 8 |
| | *sick* | 28 | 28 | 26 | 7 of 8 |

The main test was labelled by a fresh Claude session and by Gemini, each blind to the intended sense and to each other. They read the word the same way in 174 of 176 sentences, and only what both keep is frozen. Gemini alone would have kept 23 and 28. Both called every masked context casual. The labels are model-reviewed, not human-checked.

**Why there are three versions.** All revisions followed labels or design review, and came before anything was scored by a model under test.

- **Version 1** ([`pairs_v1.py`](../../examples/visible_word_sense/pairs_v1.py)) had natural sentences with different constructions: *"i **got** sick"*, about a person, against *"the track **is** sick"*, about a thing. dot pointed out that grammar alone could separate those. It stays as an audit and a broad, descriptive set. It can't support the controlled claim.
- **Version 2** ([its labels and text](../../examples/visible_word_sense/review_pairs_v2_claude.jsonl)) had shared openings. Its literal *cool* endings, such as *"we had to go find a heater"*, called for *cold*, so only 9 *cool* families were usable.
- **Version 3** uses milder endings and one shared casual opener per family. It is the last revision.

`python3 examples/visible_word_sense/pairs_v3.py` checks the table and prints its support. The reader ([`review.py`](../../examples/visible_word_sense/review.py)) refuses missing, repeated, extra or altered rows and unknown labels. Failing sentences stay in the file and are dropped by the rule, not edited.

**A limit that remains.** The literal *cool* endings mostly mention heat or a break from it, and the literal *sick* endings mostly describe symptoms or leaving early. That is what settles the sense, but it also means that context words alone can move the vector. The masked arm is there to show how much.

## 7. Order of work

Each step waits for the one before it. Anything that runs BERT waits for John's word.

1. **Done.** Trial, redesign, dot's reviews, controlled sentence table, two blind reviews.
2. **Done.** Table, kept frames and rules frozen with hashes (`python3 examples/visible_word_sense/freeze.py` verifies them).
3. **Done. Runner and tests**, on made-up states and tiny random BERTs: [`sense_run.py`](../../examples/visible_word_sense/sense_run.py) and [`sense_score.py`](../../examples/visible_word_sense/sense_score.py). No BERT run.
4. **Done. Pilot, exploratory.** The crossed set of [#4600](https://github.com/s243a/UnifyWeaver/pull/4600) has only been scored with the word masked. Its 21 *cool* and 23 *sick* families (17 and 15 register-matched, *sick* below the threshold of 16) can test the code and the score. Their masked results helped shape this question, so they can't confirm the answer. The pilot has its own unreviewed reference frames, so no frozen sentence, frames included, meets BERT before the lock.
5. **Done. Lock.** `sense_run.py lock` scores the pilot again, then writes down the code and data files, the encoded frozen sentences with their grouping, the pilot's states and report, and the four models. Its digest is published before the frozen run. The frozen export and its scoring need that digest, and refuse if any of it has changed. A code change means a new pilot.
6. **Done. Frozen run.** One export on John's PC, CPU is enough: the pinned `bert-base-uncased` (`86b5e0934494bd15c9632b12f734a8a67f723594`) and three random-weight copies, 452 short inputs each. These sentences never enter #4606's training, selection or H1.
7. The swap check, if the main result makes it worth asking. Not started.
8. **Done.** The last-layer check in §9, exploratory.

```bash
R=examples/visible_word_sense/sense_run.py
python3 $R export --study pilot  --out DIR_P
python3 $R score  --study pilot  --states DIR_P --out pilot.json
python3 $R lock   --states DIR_P --report pilot.json   # commit it and publish the digest
python3 $R export --study frozen --lock-sha DIGEST --out DIR_F
python3 $R score  --study frozen --lock-sha DIGEST --states DIR_F --out frozen.json
```

`--tiny` on either export rehearses it with tiny random models. A rehearsal and the pilot report numbers and no decision.

**Read a pass with its size.** The rule asks only whether the interval is above 0. A random network treats related endings alike, so its shift is tiny but can be steady. With a tiny random BERT standing in for the trained one (60 seeds, 2 or 4 layers, 2,000 draws), the rule passed by chance in 5% to 12% of cases per word, with shifts near 0.0001. That is a warning about the rule, not a false-positive rate for BERT. The rule is frozen and has no minimum size. The report gives the signed shift and its interval, in cosine units, for the trained model and for each random copy.

## 8. Results

Run once on John's PC on Dec 26, on CPU, under lock `ac3461a78779854f5937f00dee190f6a9d25f6a7056503c8113755fd6232e91f`. Nothing was changed afterwards. Full report: [`frozen_v1.json`](../../examples/visible_word_sense/results/frozen_v1.json). Pilot: [`pilot_v1.json`](../../examples/visible_word_sense/results/pilot_v1.json).

**The visible word's vector follows its sense for both words. Seeing the word adds to that for *cool*. For *sick* it takes some away.**

Main pairs, layer 12, mean shift in cosine units with the 95% family interval:

| | *cool*, 21 families | *sick*, 27 families |
|---|---|---|
| Visible | **+0.124** [0.055, 0.194] | **+0.045** [0.031, 0.060] |
| Visible minus random mean | +0.126 [0.056, 0.197] | +0.045 [0.031, 0.060] |
| Masked | +0.002 [−0.017, 0.020] | +0.070 [0.055, 0.086] |
| **Added by the word** | **+0.122** [0.068, 0.178] | **−0.025** [−0.043, −0.007] |
| Random copies, visible (seeds 0, 1, 2) | −0.001, −0.003, −0.002 | 0.000, +0.001, 0.000 |
| Check references, visible | +0.107 [0.044, 0.170] | +0.009 [0.001, 0.018] |
| Check references, added | +0.094 [0.047, 0.142] | −0.049 [−0.064, −0.035] |
| Families with a visible shift above 0 | 15 of 21 | 24 of 27 |
| **Frozen decision** | supported, added by the word confirmed | supported, the word pulls against context |

- ***cool*.** With the word masked, no *net* contrast is detected. That isn't the same as no movement: the two references' parts are +0.027 and −0.024, and they cancel. With the word visible both parts are positive (+0.083 and +0.041). Six families have a visible shift below 0: bus, cave, forest, lake, office and tent. All are places, which was noticed afterwards and is no reason to drop them.
- ***sick*.** The context alone moves the masked position further than the visible word moves. The visible shift is small and depends on the references: with the check pair (*dizzy*, *amazing*) it is only +0.009, and what the word adds is below 0 with both pairs. Nearly all of the visible shift comes from *ill* (+0.047) and none from *awesome* (−0.001), so the vector moves along the illness side and not toward both references. The pilot's matched pairs gave +0.044 for what the word adds, with 15 families that also differed in grammar. #4579 had the same order as the frozen run: +0.11 visible against +0.17 masked.

**Layers, descriptive only.** What *cool* adds is above 0 from layer 1 on and largest at layer 9 (+0.183). What *sick* adds is above 0 from layer 1 to 9 (largest +0.043, at layer 8), not separated from 0 at layers 10 and 11, and below 0 only at layer 12, where the masked shift goes from +0.035 to +0.070. One possible reason is that the `[MASK]` position turns into a prediction of the missing word near the last layer. This test can't show that, and the primary layer stays 12. Comparing BERT's own word predictions at each layer, on the stored states, could test it later without touching this result.

**Limits.** One model, two words, and sentences written and labelled by models. The reference frames and the three random seeds are fixed, so the intervals cover the choice of families only and say nothing calibrated about other models. The literal and praise endings use different words, so a visible shift shows that context moves the word's vector toward the matching reference. It doesn't show that BERT represents a sense apart from that context.

## 9. Follow-up: is the last layer guessing the word?

**Exploratory. The rules below were written after §8 and before any word guess was seen. Run once on John's PC on Dec 26. It can't change §8.**

In §8, what *sick* adds turns negative only at layer 12, because the masked shift jumps there from +0.035 to +0.070. A possible reason is that the `[MASK]` position turns into a guess of the missing word at the last layer.

[`layer_guess.py`](../../examples/visible_word_sense/layer_guess.py) applies BERT's own word-guess head to the vectors saved from the frozen run. No sentence goes through BERT again. First it checks that the states, code, inputs and models are the ones in the published lock and report, and that they give the published shifts again. The head must come from the same pinned checkpoint, and nothing replaces it if it can't be loaded.

For each family, with the head at layer 12 only:

- **Guess shift:** log p(*ill*) − log p(*awesome*) at the masked position, literal minus praise sentence.
- **Step:** the masked cosine shift at layer 12 minus the one at layer 11.
- **Tracks:** the correlation of the two over families.
- **Before:** the same correlation for layer 11's shift. A sentence with a strong context could raise the shift at both layers and the guess with it.

| Reading, fixed now | When, by 95% intervals |
|---|---|
| No clear positive step | the step isn't above 0 (expected for *cool*) |
| Does not fit | there is a step, but the guess shift is at or below 0 |
| Unresolved | the guess shift's interval includes 0 |
| Open | the guess shift is above 0, but *tracks* isn't, or it isn't defined |
| Compatible | *tracks* is above 0 too |
| Specific | *tracks* is also above *before*, as a paired difference |

The main references decide the reading. The check references are shown beside them, with the same intervals and bootstrap as §3. The report also gives the correlation with layer 11's shift held constant, the mean probabilities of the words, and the most likely guesses. It splits the step into the part from the masked vectors, with layer 12's references held fixed, and the part from the references changing between the layers.

**What it can't show.**

- Even "specific" doesn't make the guess the cause. Step and guess are both read from the same layer-12 vector.
- With 27 families, a correlation needs to be roughly 0.4 or more to stand out. "Open" can happen even if the idea is right.
- The guess shift is a preference between two words. Both can still be unlikely.
- The head was only trained on layer 12, so its guesses at earlier layers, which the report also lists, are rough.
- The idea came from the same sentences that test it. A clear answer still needs new ones.

```bash
G=examples/visible_word_sense/layer_guess.py
python3 $G --study frozen --states DIR_F --lock-sha DIGEST --out guess_frozen.json
python3 $G --study pilot  --states DIR_P --lock-sha DIGEST --out guess_pilot.json
```

### Result

**The idea survives for *sick*, but nothing points to the last layer in particular.** Reports: [`guess_frozen_v1.json`](../../examples/visible_word_sense/results/guess_frozen_v1.json) and [`guess_pilot_v1.json`](../../examples/visible_word_sense/results/guess_pilot_v1.json).

Frozen sentences, main references, 95% family intervals:

| | *sick*, 27 families | *cool*, 21 families |
|---|---|---|
| Step, layer 11 to 12 | +0.035 [0.027, 0.044] | −0.001 [−0.013, 0.010] |
| Guess shift, log odds | +5.64 [4.75, 6.55] | +2.66 [1.48, 3.79] |
| Tracks | 0.89 [0.77, 0.95] | 0.82 [0.67, 0.91] |
| Before (layer 11) | 0.88 [0.80, 0.94] | 0.83 [0.68, 0.92] |
| Tracks minus before | +0.003 [−0.109, 0.090] | −0.008 [−0.157, 0.129] |
| **Reading** | **compatible** | **no clear positive step** |

- ***sick*.** The jump is larger in the sentences where BERT's guess leans more to *ill*. But layer 11's shift already goes with that guess just as closely. With the check references the difference is −0.138 [−0.333, 0.000]. A strong context that raises everything is a plausible explanation, not a demonstrated one. With layer 11 held constant a link remains for the main references (0.64 [0.40, 0.82]) but not for the check ones (0.19 [−0.21, 0.58]).
- ***cool*.** Its guess also follows the sense, yet its masked shift doesn't jump. So a guess that follows the sense isn't enough evidence of a jump.
- **Most of the jump is the masked vectors moving:** +0.032 of the +0.035, with layer 12's references held fixed. That is a way of splitting the number, not of finding its cause.
- **BERT hardly ever guesses *ill*.** The guess shift is a contrast between two words, not a high chance of either. The mean probability of *ill* is 1.7% in the illness sentences and 0.02% in the praise ones. The likeliest guesses are *good*, *drunk* and *busy* against *good*, *great* and *popular*. So the masked position leans toward illness. It doesn't settle on that word.
- **With the word visible,** the last layer gives the word itself more than 99% in both senses.

The pilot's *sick* set has 15 families, so it isn't read. Its *cool* set reads "specific" with the main references and only "compatible" with the check ones. The two studies don't agree on *cool*, and the pilot's pairs also differ in grammar, so this is description only.

The late masked shift stays unexplained. A fresh test would need new sentences that cross two things rated beforehand, how strong the context is and how naturally the reference words fit the gap, with several fixed reference pairs. It isn't planned yet.
