# Where does the readout lose who did it with whom, and can two trained layers mend it?

**Plan for UnifyWeaver · Written on John's word, Jan 2, 2027 · Practice only: it looks for clues and decides nothing · dot's review is folded in, and dot cleared part 1's sentences, no run · The sentences of both parts are written (John's word, Jan 2) and frozen in `examples/late_doer`; no run and no run code yet, each waits for John's word · Follows the held-out run in [SENTENCE_SHAPE_TRANSFER_TEST.md](SENTENCE_SHAPE_TRANSFER_TEST.md), section 10**

Two questions, in two parts that can be run on their own:

1. **Where does it fail?** In the held-out run the fixed readout was right 86% of the time at layers 8 to 10, but two nested shapes stayed at one half or below.
2. **Can a short BERT learn it?** John's idea (Jan 2): keep the first four layers frozen and train two layers on top.

Tags: **[ours]** measured, **[math]** follows from the setup, **[hyp]** a prediction or estimate.

## 1. What we saw

| Nested shape | Layer 4 | Layer 6 | Layer 8 | Layer 12 |
|---|---|---|---|---|
| *Who paid A when B had only just paid C? D did.* | 0.38 | 0.43 | 0.28 | 0.16 |
| *The one who paid A on the day B from the next town paid C was in fact D.* | 0.71 | 0.72 | 0.52 | 0.39 |
| The other three held-out kinds, nested | 0.52 to 0.99 | 0.63 to 1.00 | 0.91 to 0.99 | 0.87 to 1.00 |

Share right, held-out run **[ours]**. Side by side, all five kinds are at 0.99 or better at layer 8.

In both failing shapes the doer of the outer event comes **last**, and **apart from the verb**: joined to it only by *did* or *was*. In the other three the doer comes first. So four things are mixed up: late or early, apart or beside the verb, nested or not, and the wording itself. We also noticed this after the run. Part 1 pulls them apart as far as English allows.

## 2. Part 1: where it fails

**Nothing is trained.** The readouts of the development run are used as they are, on new sentences.

**The main square,** each cell nested and side by side:

| | Named with the verb | Named apart from the verb |
|---|---|---|
| **Doer early** | **A.** Yesterday the musician, soon after the magician had at long last been paid by the ambassador, went ahead and paid the referee. | **B.** The musician was the one who, soon after the magician had at long last been paid by the ambassador, went ahead and paid the referee. |
| **Doer late** | **C.** Yesterday the musician, soon after the magician had at long last paid the ambassador, was paid by the referee. | **D.** The one who paid the musician soon after the magician had at long last paid the ambassador was clearly the referee. |

*With the verb* means inside its own phrase (*paid by the referee*), not right beside it.

**Four families.** A family is one wording of the inner event (*soon after … had at long last*, *just a few hours after … from the next town*, *shortly before … in the gray coat*, *long after … had for some reason*), used in all four cells with the same people and the same verb. So A and B have the inner event word for word the same, and so do C and D.

**What can't be pulled apart.** A twin keeps every role at its place, so an early doer needs *been paid by* inside and a late one needs *paid* **[math]**. And English names a late doer with the verb only by *by*. So the rows and columns are **bundles of wording**, and the square doesn't show that position alone causes anything.

**Three extra rows,** all late and apart. Each is a clue to one other explanation, and each also changes something else:

| Row | Sentence | What it tells apart |
|---|---|---|
| **E** | The person by whom the musician was paid soon after the magician had at long last paid the ambassador was none other than the referee. | Here the person asked about stands before the verb. Is the trouble the late doer, or a person right after an active verb? It also changes voice and focus. |
| **F** | If anyone paid the musician once the magician had at long last quietly paid the ambassador, the referee did. | The little word *did*, outside a question. It also brings an *if*. |
| **G** | The one who paid the musician soon after the magician had at long last *joined* the ambassador was clearly the referee. | Does a rival with the *same* verb cause it? It also changes the meaning. Only the first person is asked about, in G and in the D numbers it's compared with. |

- **Size:** 4 families, 8 new sets of four people, 4 orders: 7 × 2 × 4 × 8 × 4 = 1,792 sentences, a few seconds of BERT. A script checks every twin: both have the same length and the same places, and names with places alone give exactly one half **[ours]**. In G that holds only when the first person is asked: the last one belongs to the verb's event in just one of the twins, so their place would give the answer away.
- **People:** new foursomes from the held-out names, and no two people meet again. There is room for 22 such sets **[ours]**. None of the 47 held word-sense families is touched.
- **D is a close relative of a kind we have tested.** That's on purpose, because it has to fail again for the rest to mean anything.
- **Reading check:** Claude readers started inside the project went over every wording of both lists (who did it with whom, natural or not), and awkward ones were reworded. They know the project's notes, so this is not a fresh reading. So Claude and Gemini each read every wording once more in fresh sessions on John's PC, one question for each pair in a passage, before BERT sees any. A wrong, unclear or awkward row stops the list until it is reworded.

**Main number:** in the nested shapes at layers 8 to 10, how much more being apart costs a late doer than an early one: (D − C) − (B − A). The family is the unit, because more people add almost nothing. All four families are shown one by one, by layer, with layers 4 to 6 beside them, and split by who is asked about: the outer or the inner pair.

**What it can see [hyp, simulated]:** if wordings differ by 0.10, four families find a drop of 0.5 always and one of 0.3 in 79% of cases. If they differ by 0.20, that is 63% and 28%. So a large effect only.

**Fixed now, before any run.** A cell *fails* when its nested share at layers 8 to 10 is 0.65 or less, and *holds* at 0.80 or more. Between them it's unclear. **If D doesn't fail, we stop there** and don't go looking for another failure.

| If we see | It's a clue that |
|---|---|
| D fails, and A, B and C hold | late *and* apart together go with the failure |
| C fails too | a late doer may be enough |
| B fails too | a doer named apart may be enough |
| E holds | the person right after the active verb matters |
| F holds | it hangs on *the one who*, not on every doer named apart |
| G holds | the rival's same verb matters |
| D doesn't fail | nothing more: this failure didn't come back on this practice set, and we stop |

**Controls:** layer 0 must give one half for every twin, or the run stops. The two frozen models without BERT are scored too.

## 3. Part 2: four frozen layers and two trained ones

Part 1 can't tell whether BERT lacks the answer or our small readout just hasn't learned to find it. Training settles more of that, and it is also the step that matters for a smaller model.

**The models.** The same small readout (two projections of 32 numbers) sits on each one and is trained with it.

| | Layers used | Trained | Why |
|---|---|---|---|
| **4** | 4 | readout only | the starting point |
| **6** | 6 | readout only | **the main comparison:** same depth and same start as 4 + 2, so the difference is training |
| **4 + 2** | 6 | readout, and BERT's own layers 5 and 6 | **John's idea** |
| **4 + 2 new** | 6 | readout, and two fresh layers | does it matter that the two layers start as BERT's? Only with D in training |
| **8** | 8 | readout only | the best layer in the last test, as a mark to reach |
| **12** | 12 | readout only | what 10 + 2 starts from |
| **10 + 2** | 12 | readout, and layers 11 and 12 | the same number of trained weights on the whole BERT |

**Two training sets of equal size:**

- **Without late, apart doers:** the four old training kinds, *cleft*, *perception* and *complement*, and cells A to C.
- **With them:** the same, with part of it swapped for D wordings.

*Noun* and *conditional* decide when training stops, as before.

The two sets match in wordings, roles, nesting, lengths and people, and the swap is fixed beforehand. The spent sentences may be used for *training*, because nothing will be confirmed on them. The result of that test stays as it is. *Question* and both *equative* kinds stay out of both sets.

**The test is fixed before part 1 runs,** so part 1's scores can't shape it: four more wordings each of E and F, and 8 more sets of people (512 sentences). No pair of people comes back, though single names do. E and F never choose a setting or when to stop. Both lists are frozen with a digest before BERT reads anything, and part 1 neither reads nor scores part 2's sentences.

**What we compare,** on the nested shapes of E and F:

1. **4 + 2 against 6, the main one:** what training the two layers adds.
2. **4 + 2 against 8:** whether six layers get as far as the best layer did. For description only.
3. **10 + 2 against 12:** what the same training adds on the whole BERT.
4. **With against without D:** if *8* does well only with D in training, the answer could be *recovered by this readout after broader teaching*. That doesn't show that BERT uses it. If *8* still fails, that doesn't show that the answer is missing.

**Does it forget?** Training on pairs may spoil what the layers knew. So *6* and *4 + 2* each get a new sense readout, taught on the training part of the old practice sentences and scored on other word families. This isn't a test of sense. It's a check for damage.

**Worth a next step if** 4 + 2 is within 0.05 of *8* on E and F, and sense drops by no more than 0.02 against *6*. These lines are our proposal, for John to change. They prove nothing with 8 wordings, so the results and the spread over seeds are shown in full.

**The risk is too few kinds of sentence.** Two BERT layers are 14.2 million numbers, and we have a few thousand sentences in about a dozen kinds. They may learn our patterns by heart. So: a low rate (1e-5, as in the folder runs), stopping on two kinds kept for that (*noun* and *conditional*), 3 seeds, and the test on kinds never trained. Every model gets the same stopping rule, budget and seeds. If 4 + 2 is perfect in training and no better than 6 on E and F, more kinds of sentence come before more training.

## 4. Will John's card do it?

Yes, as far as we can tell. GTX 1660 SUPER, 6 GB.

| | Memory |
|---|---|
| Two top layers of e5-base trained, 256 short texts at a time **[ours,** `prototypes/embedding_student_sweep`**]** | 3.26 GiB at the peak |
| All 12 layers of BERT trained, 8 paragraphs **[ours,** `prototypes/one_model`**]** | 2.16 GiB |
| The same, 32 paragraphs **[ours]** | 3.87 GiB |
| Weights and optimizer for 4 + 2 **[math]** | about 0.4 GiB, against 1.6 GiB for training all 12 |

- **The frozen part is read once.** The output of layer 4 is saved and read back in batches, as John suggested on Jan 1. So each step only runs the two trained layers. The frozen layers have dropout off, and the saved output is first compared with a direct pass.
- **Time [hyp]:** the folder run took 0.7 s a step at 256 texts. About 1,000 steps a fit gives at most 12 minutes, and the 15 fits with trained layers at most 3 hours. Six of them are *4 + 2*, six *10 + 2* and three *4 + 2 new*, the last with D only. The 24 fits of a readout alone (4, 6, 8 and 12) add minutes. The first step is a short trial that prints time and memory.
- **Part 1 comes first.** It takes minutes, and if D doesn't fail there, part 2 needs another hard case.

## 5. How it fits with the rest

- **The sentence reader** (`prototypes/one_model`) reads the use of a word from layer 8 and pronouns from a head in layer 10. Six layers can't serve it as it is. Its two small parts would have to be taught again on a shorter BERT. BERT takes about half of its reading time on the card (0.54 of 1.01 s **[ours]**), so six layers would save about a quarter of the whole **[hyp]**.
- **Folder matching** has already tried training the top two layers: hit@10 rose from 0.796 to 0.852 **[ours]**. There all lower layers were kept. Cutting the model short is the new part.
- **Model size:** six layers are half of BERT's depth, but with the embeddings they are 66 of its 109 million numbers, or 61% **[math]**.

If 4 + 2 passes, the next step is to teach those two parts on it and see whether the reader's own scores hold. That would be a plan of its own.

## 6. What it can't show

- **Nothing here confirms anything.** The cause was guessed from a run we had seen, and the sentences are our own.
- **Failing isn't lacking.** Part 1 speaks about a fixed readout, not about what BERT holds.
- **E and F are two families.** Doing well on them doesn't mean late doers are solved in real text.
- **4 + 2 is trained for one job.** Whether six layers serve several jobs at once stays open.
