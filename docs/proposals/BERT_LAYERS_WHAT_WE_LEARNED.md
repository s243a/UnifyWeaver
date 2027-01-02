# What our tests of BERT's layers taught us

**For whoever works on this next · Jan 2, 2027 · Written at John's request · One page; the details are behind the links**

The question behind all of it: how much of BERT does a job need? That decides how far a model can be cut, and which layers to freeze or train.

Everything here is BERT base, kept frozen, read by small trained readouts on short made-up sentences. Shares are of two-way choices unless it says otherwise, so 50% is guessing.

## 1. What we can lean on

*Confirmed* means one run whose rule was fixed beforehand, on sentences nobody had scored. *Seen* means we noticed it, in practice or after a run.

| | What we found | How sure |
|---|---|---|
| 1 | **Teaching a readout on partly hidden sentences helps.** With a mixture of whole and partly hidden sentences it gets a word's sense right more often, on partly hidden sentences (+3.5 points) and on whole ones too (+2.4). | Confirmed, 48 groups of sentences, 16 words |
| 2 | **One word's sense is readable early.** 94% at layer 1 and 97% by layer 6 on whole sentences. That later layers add more wasn't shown (+1.1, could be chance). | Confirmed run, second question |
| 3 | **Who did it with whom is easy on kinds of sentence the readout was taught on.** 98% by layer 4. | Seen in practice |
| 4 | **On new kinds of sentence it is harder, and we couldn't show that it needs the higher layers.** Layers 4 to 6: 79%. Layers 8 to 10: 86%. We had asked for a gain of 10 points and got 7. | Confirmed run, the test did not hold |
| 5 | **It fails on particular kinds, and there more layers make it worse.** *Who paid A when B had just paid C? D did.* goes from 43% at layer 6 to 16% at layer 12. In both failing kinds the doer is named last and apart from the verb. | Seen after the run |
| 6 | **A sense can be placed without examples.** The point halfway between a word and a stand-in for its sense picked *cool* = chilly 91% of the time with no example of it. | Seen, one word |
| 7 | **A learned angle between word and sense overshoots.** It ended almost on the stand-in word itself. | Seen |

## 2. What that means for a smaller model

- **For one word's sense, five or six layers look like enough** for a frozen readout on sentences like ours.
- **For who did what, six frozen layers gave 84% and eight gave 87%** on new kinds of sentence. The average hides two kinds whose nested form never got past 73% at any depth.
- **None of this says what happens when layers are trained.** Our readouts read frozen layers. John's idea of four frozen layers and two trained ones is planned in [LATE_DOER_TEST.md](LATE_DOER_TEST.md), part 2.
- **His card can train two layers.** The folder-matching runs did so within 3.3 of 6 GB, and it helped there: hit@10 from 0.80 to 0.85 (`prototypes/embedding_student_sweep`).
- **The sentence reader uses layers 8 and 10 today** (`prototypes/one_model`), so it can't simply be cut to six.

## 3. What didn't work, and why

- **Tests at the ceiling.** In the first locked sense test the simplest method already won 21 of 22, so nothing could beat it. Try the simplest method in practice first.
- **Averages over early layers.** The first pairs plan compared late layers with early ones, on kinds of sentence it had been taught. It would have come out positive only because layers 1 to 3 are low. We changed the question before the real run.
- **More people instead of more kinds.** Going from 16 to 48 sets of people hardly raised the chance of a clear answer. Going from four to six kinds of sentence raised it from 43% to 71% (simulated). Kinds are the thing to collect.
- **Too few groups after review.** One test ended with 15 groups where 16 were needed, and couldn't be scored. Write about 30% more than needed.
- **A practice result that shrank.** Practice showed a gain of 23 points for the higher layers. The real run showed 7. Two practice kinds were too few to go by.

## 4. How to build a fair sentence test

These cost us the most time to learn.

1. **Make twins.** Two sentences with the same people at the same places, the same length and the same doers, and a different answer. Then names and places alone give exactly one half, and layer 0 must show it. A script checks every twin.
2. **Check who is asked, too.** If only some people are asked about, their place can give the answer away. Work the balance out for the questions as they are asked.
3. **Run models without BERT beside it.** A small one that sees only word order reached 73% on our new kinds. Without it we would have credited BERT.
4. **Hold out whole kinds of sentence,** not new names in old sentences.
5. **Fix one number, one rule and the sentences before the run,** with digests, and run once. Report it when it fails.
6. **Have the wording read by two different model families that see nothing else.** Claude and Gemini found different awkward sentences. Readers started inside the project know its notes, so they don't count as fresh.
7. **Let machine logs carry the readings.** A tool that retells an answer can change it.
8. **A fixed readout that fails doesn't show that BERT lacks the answer.** One that succeeds doesn't show that BERT uses it.
9. **Save the states once and read them in pieces.** That took a run from 2.6 to 0.5 GB (John's idea, `pair_chunks.py`).

## 5. Used up, and still fresh

**Don't score these again,** and don't tune on them for a new claim: the locked sense test, the pairs practice run, and both parts of the shapes test. Their sentences may serve as training material.

**Still unread by BERT:** the 47 reserve groups of the sense test.

**Open questions**

- Does the failure come from a doer who is late, apart, or both? Planned, practice only.
- Can two trained layers on four frozen ones do what eight frozen ones do? Planned.
- Does any of it hold in real text? Not tested. All sentences here are made up.

## 6. Where things are

| | Plan and result | Code and files |
|---|---|---|
| Earlier sense tests, with the word hidden | [MASKED_CONTEXT_SENSE_MAPPING.md](MASKED_CONTEXT_SENSE_MAPPING.md) | `examples/masked_sense_mapping` |
| A word's sense, layer by layer | [LAYERWISE_WORD_SENSE_PROJECTIONS.md](LAYERWISE_WORD_SENSE_PROJECTIONS.md), D9 | #4606, `examples/layerwise_word_sense` |
| Pairs of words, practice | [WORD_PAIR_DEPTH_TEST.md](WORD_PAIR_DEPTH_TEST.md), section 10 | #4689, `examples/word_pair_depth` |
| Pairs on new kinds of sentence | [SENTENCE_SHAPE_TRANSFER_TEST.md](SENTENCE_SHAPE_TRANSFER_TEST.md), sections 9 and 10 | #4756, `examples/sentence_shape_transfer` |
| Where it fails, and two trained layers | [LATE_DOER_TEST.md](LATE_DOER_TEST.md) | `examples/late_doer`: sentences only, no run yet |
