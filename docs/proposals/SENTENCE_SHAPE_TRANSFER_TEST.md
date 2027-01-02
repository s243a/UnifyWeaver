# Does "who did it with whom" carry over to unseen sentence shapes only from BERT's higher layers?

**Plan for UnifyWeaver · Written on John's word, Dec 31, 2026 · The sentences are written (draft #4756) and were read once by Gemini and by Claude on Jan 1, 2027 · Changed twice on Jan 1, 2027, before any BERT run: **five held-out kinds, not six**, see the amendments in section 2 · **Done: the held-out run ran once on Jan 2, 2027, and the test does not hold (section 10)** · The development run is in section 9 · Follows the pilot in [WORD_PAIR_DEPTH_TEST.md](WORD_PAIR_DEPTH_TEST.md), section 10**

**John's idea.** One word's sense needs few layers. Higher layers may tell us more about several words together.

**What the pilot hinted at.** On sentence shapes it had trained on, a small readout found who did it with whom by layer 4 or 5. On two shapes it had never seen, it did well by layer 8, and on one of them already at layer 6. Two shapes are only a lead.

**The test in one sentence.** Train a readout on a few sentence shapes, freeze it, and ask it about shapes of a different kind: is it right more often when it reads layers 8 to 10 than layers 4 to 6?

**Design.** Seven new kinds of sentence, two to practise on and five for the one real run (first planned: six). 24 scored sets of people are enough, because more people add almost nothing and more *kinds of sentence* do.

Tags: **[ours]** measured, **[math]** follows from the setup, **[hyp]** a prediction.

---

## 1. The question to the readout

As in the pilot. A sentence holds two events with the same verb and four people. The readout gets one person and the two people with the other role, and picks the partner:

> The one who thanked the nurse on the day the baker from the next town thanked the coach was in fact the pilot.
> Who thanked the nurse, the baker or the pilot?

Two small projections of 32 numbers per layer, one for the person asked about and one for the candidates. The larger dot product wins. BERT stays frozen.

## 2. The shapes

**Shapes come in twins.** A twin is two sentences of one kind, with the four people at the same places, the same people doing it, and the same length. In one the partners stand side by side (1–2, 3–4), in the other one pair is inside the other (1–4, 2–3). So names, places and roles together are right exactly half the time over a twin **[math]**. Layer 0 must give exactly one half there, for every single twin, or the run stops.

**Training: 2 kinds, 8 shapes.** These are the pilot's kinds, since they can't be held out any more.

| Kind | Side by side | One inside the other |
|---|---|---|
| Adverbial clause, active | The nurse openly thanked the baker not long before the coach openly thanked the pilot. | The nurse, after the baker was thanked by the coach, thanked the pilot. |
| Adverbial clause, passive | The nurse was thanked by the baker before the coach was openly thanked by the pilot. | The nurse, just after the baker thanked the coach, was thanked by the pilot. |
| Relative clause, active | The nurse who openly thanked the baker watched the coach who later thanked the pilot. | The nurse, standing near the baker whom the coach thanked, thanked the pilot. |
| Relative clause, passive | The nurse who was thanked by the baker once watched the coach who was later thanked by the pilot. | The nurse, who stood near the baker who thanked the coach, was later thanked by the pilot. |

**New: 8 kinds, 16 shapes.**

| Kind | Side by side | One inside the other | Use |
|---|---|---|---|
| *It was … who* | It was the nurse who thanked the baker, and the coach who later that same day thanked the pilot. | It was the nurse, not the baker (whom the coach had thanked), who thanked the pilot. | **Held out** |
| *The one who … was* | The one who thanked the nurse was clearly the baker; the one who thanked the coach was clearly the pilot. | The one who thanked the nurse, though the baker had by then already thanked the coach, was the pilot. | **Held out** |
| Question and answer (two to four short sentences) | Who thanked the nurse? The baker did. Who thanked the coach? The pilot did. | Who thanked the nurse when the baker had only just thanked the coach? The pilot did. | **Held out** |
| Telling and knowing | The nurse had openly thanked the baker and told us that the coach had also thanked the pilot. | The nurse, knowing that the baker had been thanked by the coach, then thanked the pilot. | **Held out** |
| Seeing | We saw the nurse openly thank the baker and then saw the coach openly thank the pilot. | That day the nurse, seeing the baker being thanked by the coach, thanked the pilot. | **Held out** |
| *With* | Today the nurse was thanked by the baker, with the coach having already been thanked by the pilot. | Today the nurse, even with the baker busy thanking the coach, was openly thanked by the pilot. | **Held out** |
| *The news that* | The news that the nurse had earlier that day thanked the baker soon reached the ears of the coach, who thanked the pilot. | Later that day the nurse, hearing the news that the baker had just been thanked by the coach, also thanked the pilot. | Development |
| *Had … not* | Had the nurse not thanked the baker, I think that the coach would probably never have thanked the pilot. | Surely the nurse, had the baker not been thanked by the coach, would never have thanked the pilot. | Development |

**Who got which use was drawn, not chosen.** The kinds are ordered by the SHA-256 of `SENTENCE_SHAPE_TRANSFER_TEST v1|<name>`, and the first two are for development. In the held-out six, the first and third person do it in three kinds, and the second and fourth in the other three.

**Checked with a script on these 24 sentences [ours]:** equal length and equal places within each twin, every word a single WordPiece, and every name, place and role input comes once with each answer. No surface-only model and no BERT has been tried on the new ones.

**Amendment of Jan 1, 2027, after that reading and before any BERT run.** Both readers got every who-with-whom question right. Gemini called too many sentences of two held-out kinds awkward, so both left by the limits fixed beforehand, and John chose to replace them. The panel is no longer the one first drawn up. The other ten kinds, the people, the verbs, the layers and the rule stay.

| Left | In its place | Side by side | One inside the other |
|---|---|---|---|
| *The one who … was*, as above | The same construction, reworded | The one who thanked the nurse was in fact the baker; the one who thanked the coach was in fact the pilot. | The one who thanked the nurse on the day the baker from the next town thanked the coach was in fact the pilot. |
| *With* | *Nobody … the only exception* | Nobody thanked the nurse; the only exception was the baker. Nobody thanked the coach; the only exception was the pilot. | Nobody thanked the nurse, even though by then the baker had already thanked the coach; the only exception was the pilot. |

Both readers read each new kind once, by the same limits, among rows that passed before. If one fails, everything stops and John decides; there is no third wording.

**Second amendment of Jan 1, 2027, after that second reading and before any BERT run.** The reworded *the one who … was* passed: no objection from either reader in 48 sentences. *Nobody … the only exception* failed: both readers called all 24 nested sentences awkward, because the exception comes too far from *nobody*. Everything stopped as fixed, and **John chose to go on with the five held-out kinds that passed.**

| Held out | Who does it |
|---|---|
| *The one who … was in fact* | second and fourth person |
| Question and answer | second and fourth |
| *It was … who* | first and third |
| Seeing | first and third |
| Telling and knowing | first and third |

- **The panel is selected.** It was drawn up as six, two left after a reading, two came in, and one of those left. All of that was about wording, and the pretrained BERT has read no sentence. Still, the result holds for these five kinds only.
- **Five is final.** The old way to grow (two more kinds after a weak development run) is dropped. No kind is added, whatever the development run shows.
- **The rest of the rule stays:** both parts, the 0.10, the layers. With five kinds the interval has 4 degrees of freedom. Every kind weighs the same.
- The three kinds where the first and third person do it, and the two where the second and fourth do, are also shown apart. That only describes.

Some kinds are related: two lean on *who*, and three put one event inside another clause. Some share small parts with the training shapes. Four shapes were reworded after Claude's readings on Jan 1, 2027. No who-with-whom answer was wrong; the old wordings were stilted. The wordings may still be repaired after the next reading, before BERT reads any of them. After that they are fixed, and no kind is swapped on any score.

## 3. The decision rule

For each scored set of people and each kind: share right, averaged over its two shapes, the four ways to trade places, the four people asked about and three seeds. *Low* is the mean over layers 4, 5 and 6, *high* over 8, 9 and 10. Both were fixed here from the pilot, and layer 7 lies between them.

**The idea holds in this narrow form if both do**, over the five held-out kinds:

1. high minus low is at least 0.10 on average, with its 95% interval above 0, and
2. high itself has a 95% interval above one half.

Part 2 is needed because the pilot's readout was often *worse* than guessing at low layers. Climbing from 20% to 45% would be a gain and still no use.

| Outcome | What we would say |
|---|---|
| Both hold | On these kinds of sentence, a frozen readout of who did it with whom carries over better from layers 8 to 10 than from 4 to 6 |
| Only part 2 | It carries over, and we can't say that the higher layers are better |
| Only part 1 | Higher layers do better, but carrying over above chance isn't shown |
| Neither | No support here. That doesn't disprove the idea |

**The interval counts kinds of sentence, not sentences.** With so few kinds the usual bootstrap is too sure of itself. In a small simulation with six it covered the truth 86 to 88% of the time where it should be 95%, and a *t* interval over kinds, with the spread over people added, covered 95% **[ours]**. So the *t* interval decides:

$$\bar d \pm t_{0.975,\,K-1}\sqrt{\frac{s_K^2}{K}+\frac{s_P^2}{P}}$$

Here $\bar d$ is the mean over the $K$ kinds and $P$ sets of people, $s_K$ is the SD of the kinds' means, and $s_P$ the SD of the sets' means. Both parts must hold, so no correction for two tests is needed. **This is a rule for these five selected kinds, not a 95% test for all kinds of sentence, and its intervals are nominal.** The 0.10 was added on Jan 1, 2027, before any BERT run, because of a simulation (`interval.py`). It was run again in full for five kinds (`interval_v2.json`), with uneven spreads and with kinds and people interacting. How often the rule says yes when it shouldn't **[ours]**:

| What is true | Six kinds (first plan) | **Five kinds** |
|---|---|---|
| No gain, and the kinds differ about as much at low and high layers | 0.2 to 2.1% | 0.2 to 1.9% |
| No gain at 0.90, high layers much more uneven | 0.8 to 4% | 1.5 to 5.6% |
| No gain at 0.75, high layers much more uneven | 13% | **13 to 15%** |
| A real gain, but only up to one half | 2 to 3.4% | 1.8 to 3.9% |

The weak spot is a few kinds that do far worse than the rest at the high layers: five kinds often miss them. More kinds would be the cure, not more people. So every kind's own numbers stand beside the rule. The crossed bootstrap, and the interval for exactly these five kinds (people only), are reported beside it.

**Reported in any case:** every shape and every layer, the result with one kind left out at a time and with one verb left out at a time (the same verbs and names come back within the scored sets, so the numbers hold for this list of words), the gain with everything below one half counted as one half, and log loss.

## 4. Controls, all named now

None of them has to come out a certain way, except layer 0.

- **Surface only, simple:** the pilot's linear readout of places, small words, marks and their order.
- **Surface only, strong:** a small two-layer transformer trained from zero on the same training sentences, with each person, verb and adverb replaced by its kind. Both surface-only models are trained in the development run only and then frozen with the readouts.
- **One word's role:** did this person do it, or was it done to them? It is a question about *one* word on the same sentences. If role carries over at the same layers, depth isn't special to pairs. Role is an easier task and isn't balanced against place, so it's shown with its own layer-0 and places-only baselines. Partner gain minus role gain is exploratory, and it doesn't replace the comparison with sense.
- **Only the asker, or only the candidates, read in context.** The rest comes from layer 0.
- **Raw states without a projection.**

If a surface-only model also carries over, the finding is about sentence structure that is visible in the word order. We would say so and wouldn't swap shapes to avoid it.

**How much is masked: nothing in the main test.** BERT sees every word, in training and in scoring. The small words (*after*, *who*, *by*) decide who goes with whom, so hiding them can take the answer out of the sentence. A wrong answer would then say nothing about the layers.

**Side check with one name hidden** (John asked about masking on Dec 31). In a second copy of every held-out sentence one of the four people becomes `[MASK]`, one word in 14 to 23. Each place is hidden equally often, and alike in both twins, so layer 0 still gives exactly one half. The readout isn't trained again. The sentence still shows who the hidden person goes with, so this shows how well the readout holds up without a name. It doesn't prove what the link is made of. Scores are split by whether the hidden person is asked about, is the partner, is the other candidate, or none of these. A twin swaps the partner and the other candidate, so those two groups are exactly one half at layer 0 only together: apart, they also show a taste for or against `[MASK]`. Exploratory, and it adds 960 sentences for BERT to read. The 50/15/10/10/10/5 training mixture of the word-sense test isn't used here.

**Left out: word sense.** In the pilot it needed an opening clause with a double meaning in every sentence. That clause caused nearly all the awkward wording, gave wide bands, and tripled the sentences. Role is the cheaper one-word comparison, and the locked test already has sense by layer.

## 5. Size

| Part | Sets of people | Shapes | Sentences |
|---|---|---|---|
| Train | 32 | 8 | 1,024 |
| Pick the epoch | 8 | 8 | 256 |
| Development | 16 | 4 | 256 |
| **Held out** | **24** | **10** | **960** |
| All | 80 | 22 | 2,496 |

That is a third of the pilot. The side check's copies with a hidden name come on top (960). Scored people and verbs never occur in training or development. People from the pilot may come back in new foursomes, because the readout starts from zero. None of the 47 held word-sense families is touched.

**Chance that part 1 succeeds [ours, simulated],** by the true gain and by how much it differs between kinds (SD):

| Kinds held out | Gain 0.20, SD 0.15 | Gain 0.20, SD 0.25 | Gain 0.40, SD 0.25 |
|---|---|---|---|
| 4 | 43% | 20% | 58% |
| **5** | **59%** | **27%** | **76%** |
| 6 (first plan) | 71% | 35% | 87% |

**Going from six to five costs 8 to 13 points.** So a *no* from this test would be weak evidence against the idea. More people would hardly help: with six kinds and the first column, going from 16 to 48 sets moved the chance only from about 70 to about 73%. The two pilot shapes gained 0.44 and 0.83, so a gain of 0.40 is possible and not promised **[hyp]**. The spread between kinds is unknown, and the two development kinds will give only a rough idea.

**No way to grow.** Five held-out kinds is final (second amendment).

## 6. What it can't show

- **Five kinds chosen by hand, and sifted for wording, aren't English.** The result holds for this panel, and for a readout trained on two kinds only. Training on more kinds would be a separate, exploratory comparison.
- **Carrying over isn't understanding.** Sentence structure is a likely route.
- **Readable isn't used.** It says what a readout can recover from a layer, not what BERT does with it.
- **Freezing.** It tells how deep a *frozen* BERT must be read for this. It doesn't tell whether training the layers above 6 would do as well.

## 7. Memory and time

The readouts use `pair_chunks.py` (John's batch idea), so the states stay on disk. They take about 0.5 GB, and a few hundred sentences at a time are in memory. The pilot took 26 minutes on the processor for 54 readouts. This trains 12, in the development run only, and a rehearsal at BERT's real size with random weights peaked at 1.7 GB. The graphics card isn't needed. If John wants it used, the card path first gets one small rehearsal.

## 8. Steps, each with John's word

1. **This plan,** and dot's check.
2. The sentences, the checker, and two readings, one by Claude and one by Gemini, each packet in a clean session on John's PC (`READING.md` there). Claude's earlier readings served to repair the wording and count for nothing else, because those readers had the project's notes. A kind that readers find wrong or awkward is repaired or leaves as a whole. Readers say which two people take part in each event the sentence *describes*, whether or not it happened, since *had … not* describes events that didn't. With fewer than six held-out kinds, John decides. No BERT. **Done; John chose five.**
3. The code, its rules in one fixed file (`shape_plan_v1.json`), and a rehearsal on made-up states. No BERT. **Written.**
4. The development run: training shapes and the two development kinds only. The held-out sentences aren't given to BERT. All readouts and controls are trained here and listed by digest. It decides nothing about the idea. **Done once, Jan 2, 2027; don't run it again.**
5. The real run, once, after John approves the finished development report. It trains nothing and takes those readouts as they are. **Done once on John's yes, Jan 2, 2027; never again on these sentences.**

## 9. The development run (Jan 2, 2027): practice, decides nothing

Two practice kinds, 16 sets of people, three seeds, on shapes the readout never trained on **[ours]**. The full table, chart and report are in the code draft (#4756, `examples/sentence_shape_transfer/README.md`).

| | Layers 4 to 6 | Layers 8 to 10 | Gain |
|---|---|---|---|
| Who did it with whom | 0.765 | 0.990 | 0.225 |
| *The news that …* | 0.685 | 0.991 | 0.306 |
| *Had … not …* | 0.845 | 0.988 | 0.143 |
| One person's role | 0.617 | 0.801 | 0.185 |

- At layers 5 and 6 the readout is *below* guessing (about 35% right) on one of the four new shapes. It learned something there that fits the training shapes and misleads on this one.
- One person's role gains nearly as much as the pair. So even a yes from the held-out run would say that higher layers carry a readout over to new shapes better. It would not say that this is special to pairs of words.
- No kind, wording, layer or rule changes because of these numbers.

## 10. The held-out run (Jan 2, 2027): the test does not hold

Five held-out kinds, 24 sets of people, once **[ours]**. Full table, chart and report: code draft #4756, `examples/sentence_shape_transfer/README.md`.

| | Layers 4 to 6 | Layers 8 to 10 | Gain |
|---|---|---|---|
| Who did it with whom | 0.791 | 0.862 | 0.072 (interval −0.027 to 0.170) |
| One person's role (comparison, decides nothing) | 0.656 | 0.886 | 0.230 (0.107 to 0.352) |

- **Part 1 fails:** the gain is below 0.10 and its interval holds 0. **Part 2 holds:** the high layers are above one half (interval 0.656 to 1.069). Outcome, as fixed beforehand: it carries over, and the higher layers aren't shown to be better.
- **This is no support for the idea that pairs of words need the higher layers.** It doesn't disprove it either. The one-person question gained more, but it isn't balanced against place, and no difference between the two gains is established (−0.158, interval −0.324 to 0.008).
- **It carries over unevenly.** Three kinds reach 0.95 or more. Two fail in their nested shape, and get worse with depth: *Who paid A when B had only just paid C? D did.* falls from 0.42 to 0.27. This was seen after the run, so it's a lead **[hyp]**: the readout may pair people by nearby clauses, and misses a doer who is named apart from the verb.
- **Words and places alone** solve two of the five kinds, so those say little about BERT. Over all ten shapes the controls without BERT get 0.73 and 0.67.
- **For freezing layers:** on new shapes this readout is at 0.84 by layer 6 and 0.87 at its best, layer 8. That describes this panel only. It doesn't show that six layers are enough in general, or that freezing BERT there does the same, and the mean hides the two nested shapes that fail.

These sentences are used up. dot's suggestion for a next step, if John wants one: practice only, with new sentences, crossing where the doer stands (early or late), how the doer is named (with the verb, or apart as in *D did*), and nested against side by side. John asked for that plan on Jan 2: [LATE_DOER_TEST.md](LATE_DOER_TEST.md).
