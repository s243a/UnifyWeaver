# Does "who did it with whom" carry over to unseen sentence shapes only from BERT's higher layers?

**Plan for UnifyWeaver · Written on John's word, Dec 31, 2026 · The sentences are written (draft #4756) and were read once by Gemini and by Claude on Jan 1, 2027 · Two kinds are replaced, see the amendment in section 2 · No run code and no BERT run yet · Follows the pilot in [WORD_PAIR_DEPTH_TEST.md](WORD_PAIR_DEPTH_TEST.md), section 10**

**John's idea.** One word's sense needs few layers. Higher layers may tell us more about several words together.

**What the pilot hinted at.** On sentence shapes it had trained on, a small readout found who did it with whom by layer 4 or 5. On two shapes it had never seen, it did well by layer 8, and on one of them already at layer 6. Two shapes are only a lead.

**The test in one sentence.** Train a readout on a few sentence shapes, freeze it, and ask it about shapes of a different kind: is it right more often when it reads layers 8 to 10 than layers 4 to 6?

**Recommendation.** Eight new kinds of sentence, two to practise on and six for the one real run. 24 scored sets of people are enough, because more people add almost nothing and more *kinds of sentence* do.

Tags: **[ours]** measured, **[math]** follows from the setup, **[hyp]** a prediction.

---

## 1. The question to the readout

As in the pilot. A sentence holds two events with the same verb and four people. The readout gets one person and the two people with the other role, and picks the partner:

> The one who thanked the nurse on the day the baker from the next town thanked the coach was in fact the pilot.
> Who thanked the nurse, the baker or the pilot?

Two small projections of 32 numbers per layer, one for the person asked about and one for the candidates. The larger dot product wins. BERT stays frozen.

## 2. The shapes

**Shapes come in twins.** A twin is two sentences of one kind, with the four people at the same places, the same people doing it, and the same length. In one the partners stand side by side (1–2, 3–4), in the other one pair is inside the other (1–4, 2–3). So names, places and roles together are right exactly half the time over a twin **[math]**. Layer 0 must give exactly one half there, or the run stops.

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

Some kinds are related: two lean on *who*, and three put one event inside another clause. Some share small parts with the training shapes. Four shapes were reworded after Claude's readings on Jan 1, 2027. No who-with-whom answer was wrong; the old wordings were stilted. The wordings may still be repaired after the next reading, before BERT reads any of them. After that they are fixed, and no kind is swapped on any score.

## 3. The decision rule

For each scored set of people and each kind: share right, averaged over its two shapes, the four ways to trade places and three seeds. *Low* is the mean over layers 4, 5 and 6, *high* over 8, 9 and 10. Both were fixed here from the pilot, and layer 7 lies between them.

**The idea holds in this narrow form if both do**, over the six held-out kinds:

1. high minus low is at least 0.10 on average, with its 95% interval above 0, and
2. high itself has a 95% interval above one half.

Part 2 is needed because the pilot's readout was often *worse* than guessing at low layers. Climbing from 20% to 45% would be a gain and still no use.

| Outcome | What we would say |
|---|---|
| Both hold | On these kinds of sentence, a frozen readout of who did it with whom carries over better from layers 8 to 10 than from 4 to 6 |
| Only part 2 | It carries over, and we can't say that the higher layers are better |
| Only part 1 | Higher layers do better, but carrying over above chance isn't shown |
| Neither | No support here. That doesn't disprove the idea |

**The interval counts kinds of sentence, not sentences.** With six kinds the usual bootstrap is too sure of itself. In a small simulation it covered the truth 86 to 88% of the time where it should be 95%, and a *t* interval over kinds (5 degrees of freedom, with the spread over people added) covered 95% **[ours]**. So the *t* interval decides:

$$\bar d \pm t_{0.975,\,K-1}\sqrt{\frac{s_K^2}{K}+\frac{s_P^2}{P}}$$

Here $\bar d$ is the mean over the $K$ kinds and $P$ sets of people, $s_K$ is the SD of the kinds' means, and $s_P$ the SD of the sets' means. Both parts must hold, so no correction for two tests is needed. **This is a rule for these six kinds, not a 95% test for all kinds of sentence.** The 0.10 was added on Jan 1, 2027, before any BERT run, because of the simulation below. The simulation is committed (`interval.py`) and was repeated with no true effect, with uneven spreads and with kinds and people interacting. With no true gain, the rule says yes in at most about 2% of runs when the kinds differ about as much at low and high layers. Its weak spot is a few kinds that do far worse than the rest at the high layers: six kinds often miss them, and it is then wrong in up to 13% of runs. More kinds would be the cure, not more people. The crossed bootstrap, and the interval for exactly these six kinds (people only), are reported beside it.

**Reported in any case:** every shape and every layer, the result with one kind left out at a time and with one verb left out at a time (the same verbs and names come back within the scored sets, so the numbers hold for this list of words), the gain with everything below one half counted as one half, and log loss.

## 4. Controls, all named now

None of them has to come out a certain way, except layer 0.

- **Surface only, simple:** the pilot's linear readout of places, small words, marks and their order.
- **Surface only, strong:** a small two-layer transformer trained from zero on the same training sentences, with each person, verb and adverb replaced by its kind.
- **One word's role:** did this person do it, or was it done to them? It is a question about *one* word on the same sentences. If role carries over at the same layers, depth isn't special to pairs. Role is an easier task and isn't balanced against place, so it's shown with its own layer-0 and places-only baselines. Partner gain minus role gain is exploratory, and it doesn't replace the comparison with sense.
- **Only the asker, or only the candidates, read in context.** The rest comes from layer 0.
- **Raw states without a projection.**

If a surface-only model also carries over, the finding is about sentence structure that is visible in the word order. We would say so and wouldn't swap shapes to avoid it.

**How much is masked: nothing in the main test.** BERT sees every word, in training and in scoring. The small words (*after*, *who*, *by*) decide who goes with whom, so hiding them can take the answer out of the sentence. A wrong answer would then say nothing about the layers.

**Side check with one name hidden** (John asked about masking on Dec 31). In a second copy of every held-out sentence one of the four people becomes `[MASK]`, one word in 14 to 23. Each place is hidden equally often, and alike in both twins, so layer 0 still gives exactly one half. The readout isn't trained again. The sentence still shows who the hidden person goes with, so this shows how well the readout holds up without a name. It doesn't prove what the link is made of. Scores are split by whether the hidden person is asked about, is the partner, is the other candidate, or none of these. Exploratory, and it adds 1,152 sentences for BERT to read. The 50/15/10/10/10/5 training mixture of the word-sense test isn't used here.

**Left out: word sense.** In the pilot it needed an opening clause with a double meaning in every sentence. That clause caused nearly all the awkward wording, gave wide bands, and tripled the sentences. Role is the cheaper one-word comparison, and the locked test already has sense by layer.

## 5. Size

| Part | Sets of people | Shapes | Sentences |
|---|---|---|---|
| Train | 32 | 8 | 1,024 |
| Pick the epoch | 8 | 8 | 256 |
| Development | 16 | 4 | 256 |
| **Held out** | **24** | **12** | **1,152** |
| All | 80 | 24 | 2,688 |

That is a third of the pilot. The side check's copies with a hidden name come on top (1,152). Scored people and verbs never occur in training or development. People from the pilot may come back in new foursomes, because the readout starts from zero. None of the 47 held word-sense families is touched.

**Chance that part 1 succeeds [ours, simulated],** by the true gain and by how much it differs between kinds (SD):

| Kinds held out | Gain 0.20, SD 0.15 | Gain 0.20, SD 0.25 | Gain 0.40, SD 0.25 |
|---|---|---|---|
| 4 | 46% | 20% | 59% |
| **6** | **75%** | **37%** | **86%** |
| 8 | 90% | 52% | 97% |
| 10 | 96% | 62% | 99% |

With six kinds and the first column, going from 16 to 48 sets of people moves the chance only from about 70 to about 73%. The two pilot shapes gained 0.44 and 0.83, so a gain of 0.40 is possible and not promised **[hyp]**. The spread between kinds is unknown, and the two development kinds will give only a rough idea.

**One way to grow, fixed now:** if either development kind gains less than 0.20, two more kinds are written and read, for eight held out and never more. That is settled before BERT sees any held-out sentence.

## 6. What it can't show

- **Six kinds chosen by hand aren't English.** The result holds for this panel, and for a readout trained on two kinds only. Training on more kinds would be a separate, exploratory comparison.
- **Carrying over isn't understanding.** Sentence structure is a likely route.
- **Readable isn't used.** It says what a readout can recover from a layer, not what BERT does with it.
- **Freezing.** It tells how deep a *frozen* BERT must be read for this. It doesn't tell whether training the layers above 6 would do as well.

## 7. Memory and time

The readouts use `pair_chunks.py` (John's batch idea), so the states stay on disk. They take about 0.5 GB, and a few hundred sentences at a time are in memory. The pilot took 26 minutes on the processor for 54 readouts, and this needs about 15. The graphics card isn't needed. If John wants it used, the card path first gets one small rehearsal.

## 8. Steps, each with John's word

1. **This plan,** and dot's check.
2. The sentences, the checker, and two readings, one by Claude and one by Gemini, each packet in a clean session on John's PC (`READING.md` there). Claude's earlier readings served to repair the wording and count for nothing else, because those readers had the project's notes. A kind that readers find wrong or awkward is repaired or leaves as a whole. Readers say which two people take part in each event the sentence *describes*, whether or not it happened, since *had … not* describes events that didn't. With fewer than six held-out kinds, John decides. No BERT.
3. The code, its rules in one fixed file, and a rehearsal on made-up states. No BERT.
4. The development run: training shapes and the two development kinds only. The held-out sentences aren't given to BERT.
5. The real run, once.
