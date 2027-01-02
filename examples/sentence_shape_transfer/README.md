# Sentences for the shape-transfer test

Plan: `docs/proposals/SENTENCE_SHAPE_TRANSFER_TEST.md` (draft #4605). **Both stages have run, once each, and are used up. Result: higher layers aren't shown to carry *who did it with whom* over better.** Don't run, score or extend this set again: a new question needs new kinds of sentence.

| File | What it holds |
|---|---|
| `shape_pool.py` | The 12 kinds of sentence, the two that replace awkward ones, the writing rules, the balance check and the copies with one name hidden |
| `shape_sets_v1.txt` | 80 sets of four people and a verb: 32 to train, 8 to pick the epoch, 16 for development, 24 held out |
| `shape_review.py` | The six reader files, and the rules for which kinds and sets stay (fixed before any reading) |
| `shape_packets_v1.json` | Hashes of the sets, the 2,688 sentences and the six files |
| `shape_packets_v2.json` | The same for the amended 2,688 sentences and the two files of the second reading, and the two programs that read them |
| `shape_review_v1_development.jsonl` | Claude's development readings of the final sentences |
| `shape_review_v1_gemini.jsonl`, `shape_review_v1_claude.jsonl`, and the same with `v2` | The clean readings, first and second |
| `results/readings_v1.json`, `results/readings_v2.json` | Their setups, tries, receipts, replies and manifest, as they came back. The logs stay on John's PC |
| `shape_read.py`, `READING.md` | How the two clean readings are run: every try recorded, every packet checked by hash |
| `interval.py`, `results/interval_v2.json` | The test's interval and rule, and how often they are right on made-up numbers, for five kinds (`interval_v1.json`: six) |
| `shape_plan.py`, `results/shape_plan_v1.json` | Every rule of the run and the digests of its inputs, pinned |
| `shape_run.py`, `shape_gate.json` | The run in two stages, development and held out, and the gate of each |
| `shape_surface.py` | The controls that never see BERT |
| `results/shape_development_v1.json`, `plot_development.py` | The development run's report, byte for byte as it came back, and its chart |
| `results/shape_held_v1.json`, `plot_held.py` | The same for the held-out run |

```
python3 examples/sentence_shape_transfer/shape_pool.py          # every rule, and exactly one half from names and places
python3 examples/sentence_shape_transfer/shape_pool.py show     # one set in every shape
python3 examples/sentence_shape_transfer/shape_review.py gate
python3 examples/sentence_shape_transfer/shape_review.py amended  # the decision on the replacements
python3 examples/sentence_shape_transfer/interval.py
python3 examples/sentence_shape_transfer/shape_plan.py
```

## The readings

**Done on Jan 1, 2027: one clean reading each by Gemini and Claude**, as in [READING.md](READING.md). Twelve sessions, each packet right on the first try, no tool call. Only these two decide which kinds and sets stay.

| | Who with whom | Not called natural |
|---|---|---|
| Claude | 512 of 512 right | 0 |
| Gemini | 512 of 512 right | 26 |

**By the rule fixed beforehand, two of the six held-out kinds leave:** *the one who … was* (Gemini found 12 of 24 awkward in the nested shape) and *with* (4 of 24 side by side and 6 of 24 nested, where 3 are allowed). Gemini says that the inner clause splits subject and verb, and that *busy hiring* one person sounds odd. Every set of people stays. Four held-out kinds are left, fewer than the six planned, so John was asked. Nothing about these sentences was hard to understand; the objection is to style.

The two readers disagree about that: Claude called all 26 natural.

## The amendment of Jan 1, 2027

**John chose to replace the two kinds. This is a change to the design, made after a reading and before any BERT model has read a sentence.** The first reading stays as it was, and the test is no longer on the panel first drawn up.

| Left | In its place | Side by side | One inside the other |
|---|---|---|---|
| *the one who … was*, with a *though* clause | `equative restrictive`: the same construction, reworded | The one who paid the musician was in fact the magician; the one who paid the ambassador was in fact the referee. | The one who paid the musician on the day the magician from the next town paid the ambassador was in fact the referee. |
| *with* | `exceptive`: a new construction | Nobody paid the musician; the only exception was the magician. Nobody paid the ambassador; the only exception was the referee. | Nobody paid the musician, even though by then the magician had already paid the ambassador; the only exception was the referee. |

- **Unchanged:** the ten kinds that passed, all 80 sets of people and verbs, who does it in which place (three kinds each way), the layers, the rule, and the limits for a reading. Names and places alone are right exactly half the time in the new kinds too.
- **The second reading:** two files of 88 rows, once by Gemini and once by Claude, in clean sessions as before. All 96 readings of the new kinds are in them: both shapes, 24 sets each. The other 80 rows are anchors: four rows of each shape that passed, the very rows of the first reading, taken in the order of their ids. (Gemini had found one of these 80 awkward.)
- **When it stops, fixed before the reading:** if a reader gets more than 4 of the 80 anchors wrong or calls more than 12 not natural, the reading decides nothing. If a shape of a new kind fails the old limits (more than 1 wrong or more than 3 not natural of 24), its kind is out. Either way everything stops and John decides. There is no other wording, and no going on with fewer kinds by itself.
- **Who decides:** both readers or nobody. `shape_review.py amended` takes no single reader. Before it counts, it repeats the whole audit of both readings from what came back (`results/readings_v*.json`) and compares every answer. If anything speaks for stopping, it gives out no sets. The later run with BERT has to take its kinds and sets from `panel()`, which refuses in the same cases.
- **The anchors** only show whether the readers are as steady as before. They never reopen a kind that passed. They can't show that a session is more lenient than the first ones were.

**The second reading, done once on Jan 1, 2027** (four sessions, each packet right on the first try, no tool call):

| | Who with whom | Anchors not natural (12 of 80 allowed) | Reworded *the one who … was* | *Nobody … the only exception* |
|---|---|---|---|---|
| Claude | 176 of 176 right | 0 | 0 of 48 | side by side 0 of 24, **nested 24 of 24** |
| Gemini | 176 of 176 right | 2 | 0 of 48 | side by side 0 of 24, **nested 24 of 24** |

**The reworded kind passes, and the new kind fails.** Both readers say that the exception comes too far from *nobody*. By the rule fixed beforehand everything stops here, nothing goes on before John decides.

## The second amendment of Jan 1, 2027

**John chose to go on with the five held-out kinds that passed.** `five()` opens on exactly the outcome he was shown and on no other. Five is final: the old way to grow after a weak development run is dropped. `panel()` is the only source of kinds and sets for a run, and answers for a stage only when its gate is open.

**Done: development readings by Claude.** They served to repair the wording and count for nothing else. 512 of the 2,688 sentences are read: every new shape once per set of people, and the training shapes 20 times each. Each reader was a separate session that got one file and no answers. But sessions started here are also given the project's notes, and those say that this test is planned and that one name is hidden in a side check.

No who-with-whom answer was wrong in any round. The repairs were all about wording:

| Round | Read | Not natural | Changed afterwards |
|---|---|---|---|
| 1 | 512 | 65 | *with* (both shapes), *the news that*, three adverbs or verbs |
| 2 | 512 | 55 | *with* again, *the one who* (side by side), *the news that*; *tricked* became *served* |
| 3 | 512 | 14 | *the one who* (one inside the other) |
| 4 | 48 of *the one who*, 48 others | 24 | the same shape once more |
| 5 | 4 candidate wordings of it, 24 sentences each, and 48 others | 2 | a wording that no reader objected to |
| 6 | 48 of *the one who*, 32 others | 0 | nothing |

The kept file holds round 6 for *the one who* and round 3 for everything else. In round 2 one answer file had five broken quote marks. The rows were split again by hand, and no answer was changed.

Readers differ in strictness: *though … had already* passed 48 of 48 in rounds 1 and 2, and a close variant failed 12 of 24 in round 3.

## The run

Two stages, in `shape_run.py`. Each refuses changed inputs, rules, code or libraries, and never writes over a report.

1. **Development.** BERT reads 1,536 sentences: training, selecting and the two development kinds. Twelve readouts (4 arms, 3 seeds, 13 layers each) and the surface-only controls are trained, and listed by digest before anything new is scored. It decides nothing. Its report is committed.
2. **Held out, once.** BERT reads 960 held-out sentences and 960 copies with one name hidden. Nothing is trained: the stage takes the readouts, scales, temperatures and controls of the development run, by digest.

**The gates.** `develop` opens after dot's review. `held` opens only when John has approved the finished development report, and then names that report's digest and commit. The stage checks that the report is committed here, that its receipt, inputs, states, roster and readouts fit together, and that code, libraries, plan and model are the same.

**Once means once.** A real run takes no paths: everything goes to one fixed folder per stage. Right before BERT reads, it writes a note there. From then on the stage doesn't start again. Going on after a stop needs John's word, as a digest in the gate file of the receipt and of every trace so far. Each attempt leaves a new trace, so an approval is good for one.

**Layer 0** is checked twin by twin, for every arm, seed, readout, order and question, also with a name hidden: the two margins must be opposite numbers, and their shares right must add up to exactly one, or the run stops. So errors can't cancel in a mean. Each distinct layer-0 state is projected once, so that rounding can't decide a question. A twin swaps the partner and the other candidate, so those two groups are balanced only together.

**Rehearsed on made-up states.** With a link that only the high layers carry over, the rule says both parts hold (low 0.50, high 0.95). With a link in every layer, only part 2. With none, neither. With a BERT of real size and random weights, both stages gave one half everywhere (neither part) and took at most 1.9 GB.

**A rehearsal never tries the surface-only controls on a held-out shape.** On the two development kinds, tried here: the simple one gets 0% side by side and 100% nested, and the strong one about one half over each twin. So neither carries over there.

## The held-out run: done once, and the test does not hold

On John's yes, on his PC, Jan 2, 2027, 04:44 UTC, at `1bbe438d8`: 40 seconds, at most 1.9 GB, processor only. It trained nothing. Its receipt, inputs, plan, code, model, gate and states fit together, equal this checkout, and name the approved development report.

| Five held-out kinds, 24 sets | Layers 4 to 6 | Layers 8 to 10 | Gain |
|---|---|---|---|
| **Who did it with whom** | 0.791 | 0.862 (interval 0.656 to 1.069) | **0.072 (−0.027 to 0.170)** |

- **Part 1 fails.** The gain had to be at least 0.10 with an interval above 0. It is neither.
- **Part 2 holds.** The high layers are above one half. So the fixed outcome is: *it carries over, and the higher layers aren't shown to be better.*

That isn't proof that depth doesn't matter. On these five chosen kinds the nominal interval ends at 0.17, which doesn't rule out a larger gain for English in general. The practice run's 0.225 didn't come back. An interval that passes 1 is a property of the t interval, not a possible share. Every seed, every kind left out and every verb left out gives the same outcome.

![Share right by layer on the five held-out kinds](results/shape_held_v1.png)

| Kind | Low | High | Gain | High, side by side | High, nested | Without BERT: simple, strong |
|---|---|---|---|---|---|---|
| *The one who … was* | 0.644 | 0.740 | 0.096 | 0.975 | **0.505** | 0.50, 0.47 |
| *Who …? X did.* | 0.651 | 0.633 | −0.019 | 0.999 | **0.266** | 0.50, 0.52 |
| *It was … who* | 0.757 | 0.949 | 0.192 | 0.999 | 0.899 | 0.63, 0.59 |
| *… saw X do it* | 0.943 | 0.992 | 0.049 | 1.000 | 0.984 | 1.00, 0.83 |
| *… told us that* | 0.957 | 0.997 | 0.040 | 0.998 | 0.997 | 1.00, 0.94 |

**Where it fails, and what that may teach.** What follows was read off after the run. It is a lead, not a finding.

- **Two nested shapes fail, and depth makes them worse.** In *Who paid A when B had only just paid C? D did.* the readout is right 42% of the time at the low layers, 27% at the high ones and 16% at layer 12. In *The one who paid A on the day B … paid C was in fact D* it falls from 72% to 51% to 39%. In both, the outer doer is named only at the very end, by *D did* or *was in fact D*, far from the verb. Training shapes put a doer at the end too, but always right after *… by*. The same kinds side by side are at 97% or more. So at the high layers the readout is systematically wrong on the nested question, and near chance on nested *the one who … was*. Neither is a formal test of one kind.
- **Two kinds are easy without BERT.** The simple control, which sees only places, small words and marks, gets *… saw X do it* and *… told us that* all right. So these two say little about BERT. They also had almost no room to gain.
- **Over all ten new shapes the controls get 0.73 (simple) and 0.67 (strong),** against 0.79 and 0.86 for the readout at low and high layers.

**Did this one person do it?** This one-person question was named beforehand as a comparison and decides nothing. It goes from 0.656 to 0.886: a gain of 0.230, interval 0.107 to 0.352, and all five kinds gain. Partner gain minus role gain is −0.158 (−0.324 to 0.008). So no difference between the two gains is established. Role isn't balanced against place, and several of its layers hadn't settled.

**One name hidden** (exploratory): hiding a name changes the mean at layers 8 to 10 by about one point at most, whoever is hidden. At layer 12, hiding the one who asks takes it from 83% to 63%.

**Right more often isn't the same as surer for good reason.** The log loss didn't improve reliably from the low to the high layers: change −303, nominal interval −1,233 to 628, where above 0 is better.

**By layer:** 0.76, 0.77 and 0.84 at layers 4, 5 and 6, then 0.84, 0.87, 0.86 and 0.86 at 7 to 10. So on this panel most of what this readout gets is there by layer 6. That doesn't show that six layers are enough in general, or that freezing or cutting BERT there does the same, and the mean hides the two nested shapes that fail.

**What may be said.** A *fixed readout*, trained on eight shapes, carries over to these five kinds above chance and not reliably. Nothing here says that BERT understands the relation, or that the relation is missing where the readout fails: another readout, or more training shapes, might find it.

## The development run: done once, decides nothing

It ran on John's PC on Jan 2, 2027, 01:18 to 01:34 UTC, at `ad649b5c8`: 15.8 minutes, at most 1.75 GB, processor only. Its receipt, inputs, plan, code, model, states and roster fit together and equal this checkout. No held-out sentence was made into an input.

![Share right by layer on the two practice kinds](results/shape_development_v1.png)

| Two practice kinds, 16 sets | Layers 4 to 6 | Layers 8 to 10 | Gain |
|---|---|---|---|
| **Who did it with whom** | 0.765 | 0.990 | 0.225 |
| *The news that …* | 0.685 | 0.991 | 0.306 |
| *Had … not …* | 0.845 | 0.988 | 0.143 |
| Only the asker read in context | 0.662 | 0.830 | 0.168 |
| Only the candidates read in context | 0.739 | 0.892 | 0.153 |
| Did this one person do it (role) | 0.617 | 0.801 | 0.185 |

Drawing the sets again gives a gain of 0.213 to 0.236. That covers new people in these two kinds, not new kinds of sentence. Each seed alone: 0.221 to 0.230.

- **The low layers aren't just unsure, they are often wrong the same way.** On *the news that …* with the events side by side, layers 5 and 6 are right about 35% of the time, below guessing. Layer 7 gets 89%, layer 8 gets 99%. At those same layers the nested shape is right 96% and 99% of the time.
- **Where the change comes differs by kind.** *Had … not …* is at 97% or more in both shapes from layer 6, so its gain comes from layers 4 and 5.
- **The role question gains nearly as much** (0.185 against 0.225). So the gain isn't shown to be special to pairs of words: reading any role off a new shape may be what gets better. Role isn't balanced against place, so the two gains compare only loosely.
- **Above layer 7 there is little room left,** so the high layers can't be told apart here.
- **Without BERT** neither control carries over: both get one half over each pair of shapes.
- **Did the readouts settle?** All did at layers 8 to 10. In the low band one of nine didn't: layer 5, seed 2, whose best epoch was 579 of at most 600. The other unsettled ones of the main arm are at layers 2 and 3. Nothing is trained again.

**What it meant for the held-out run** (written before that run). The numbers show that the readouts work and that the rule has room to say yes or no. They come from the two kinds that were used to practise, so they are no evidence for the idea, and they change no kind, wording, layer or rule.

## The interval and the rule

The test holds if both do, over the held-out kinds:

1. the high layers beat the low ones: the mean gain is at least 0.10, and its t interval lies above 0;
2. the t interval of the high layers' share right lies above one half.

**This is a rule for these five selected kinds, not a 95% test for all kinds of sentence, and the intervals are nominal.** On made-up numbers, how often it says yes (both parts) when it shouldn't:

| What is true | Six kinds (first plan) | Five kinds |
|---|---|---|
| No gain, and the kinds differ about as much at low and high layers | 0.2 to 2.1% | 0.2 to 1.9% |
| No gain at 0.90, high layers much more uneven | 0.8 to 4% | 1.5 to 5.6% |
| No gain at 0.75, high layers much more uneven | **13%** | **13 to 15%** |
| A real gain, but only up to one half | 2 to 3.4% | 1.8 to 3.9% |

The weak spot is a few kinds that do far worse than the rest at the high layers: five kinds often miss them. Without the 0.10 the interval alone was wrong up to 58% of the time in the worst case tried (one kind in ten fails badly); with it, 6%. Where a few kinds lie far below the rest, it is still wrong in up to 10%. The interval covers the truth at least 95% of the time when the kinds differ evenly, 89% when a few lie far to one side, and as little as 42% when one kind in ten fails badly.

A true gain of 0.20 that differs between kinds by 0.15 (SD) is found in 59% of runs (six kinds: 71%), so a *no* would be weak evidence against the idea.
