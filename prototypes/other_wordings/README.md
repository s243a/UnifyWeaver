# Other wordings

A ready-made model that judges whether a sentence implies the search puts more right sentences in the top 10 than a check that the search's words are there. Prolog's check of who did what added almost nothing to it on these searches, but in a separate test on simple sentences it noticed reversed statements that the model accepted. The rules of the test were fixed before any new sentence was judged or scored ([PLAN.md](PLAN.md)), and it was run once on 2026-12-27.

## Result: 100 new searches, the same 30 sentences for every arm

| Arm | Right sentences in the top 10 | Share of the right ones found | A right one stands above a wrong one |
|---|---|---|---|
| Encoder (cosine) | 1.63 | 44% | 0.58 |
| Word check, then cosine | 2.22 | 65% | 0.74 |
| Word check + Prolog | 2.29 | 68% | 0.76 |
| **Model** | **2.82** | **82%** | **0.89** |
| Model + Prolog | 2.88 | 84% | 0.91 |

| Planned comparison, precision@10 | Gain (95% interval) | Searches better / worse / same | Decision |
|---|---|---|---|
| **Primary:** model − words | **+0.060 (+0.037 to +0.083)** | 37 / 5 / 58 | gain |
| Second: model + Prolog − model | +0.006 (−0.001 to +0.014) | 6 / 2 / 92 | no useful gain |

- **It holds however the labels are read:** counting *unsure* as right (+0.076), each reader alone (+0.059 and +0.054), and without the two searches whose right answers are mostly bare names (+0.060). The lower end is above δ = 0.02 each time.
- **Other wordings:** 138 of the 412 right sentences don't have the search's words. The model's top 10s hold 79 of them and the word check's 31.
- **31 searches** have no right sentence among their 30, so no arm can do anything there.
- **What it doesn't show:** a gain over searching all of Wikipedia. Every arm reorders the same approximate shortlist from RELEVER's judged paragraphs.

The two readers agreed on 97.2% of 3,000 pairs (kappa 0.90), and a third settled 150. All three are one model family and may share the scoring model's idea of "implies". No human has checked these labels.

## Who did it to whom

A separate diagnostic, picked for sentences where direction matters. It doesn't measure how often the model errs in general. The sentences come from Wikipedia, and in each one name acts on another, such as "InSoft was bought by Netscape". Each is asked as a search the right way round ("At least one of the companies bought InSoft") and the wrong way round ("InSoft bought at least one of the companies"). Only sentences that both blind readers settle are counted.

| | 67 sentences, where a gap in a rule was found and closed | 69 fresh sentences |
|---|---|---|
| Model accepts the right way | 67 | 69 |
| **Model accepts the wrong way** | **35** | **47** |
| Prolog matches the right way, on spaCy's parse | 66 | 68 |
| Prolog matches the wrong way | 0 (23 before the fix) | 0 |
| Wrong ways that the model accepts and Prolog calls a mismatch | 33 of 35 | 45 of 47 |

With both names given ("InSoft bought Netscape"), the model accepts 6 of 73 wrong ways on the fresh sentences. So it mostly loses the direction when one side is left open, as a search does.

These sentences are easy for a parser: two names around one verb. In the 100 searches the picture is different. Prolog called 37 sentences a mismatch and 11 of them were right, and of the 16 in the model's top 10s, 10 were right. dot tried the extreme afterwards, every mismatch below all other candidates: the model's 282 right sentences in the top 10s became 275. That is a look back and not a reason to choose a setting on this test. Few of those searches have a natural reverse.

## What follows

- On a shortlist like this one, the model orders sentences better than the hand-written word lists do. It still needs each search written as a question, and Prolog's part still needs the word lists.
- Keep Prolog for questions where direction decides, such as who bought whom, and test it there as a check on what the model accepts. As part of a ranking it didn't help: [who_did_what](../who_did_what/README.md).
- **Still open:** a blind check of 60 pairs by someone outside this model family. The pairs were drawn before scoring (`judge.py audit`), and nobody has judged them yet. Their answers would stand beside the result and change no label.

## Files

| File | What it does |
|---|---|
| `pick_searches.py` | picks 100 new RELEVER searches from names and query texts (`searches.json`) |
| `questions.json`, `words.json` | each search as a question, and its word list, written from the query text |
| `candidates.py` | the 30 closest sentences for each search |
| `wording.py` | the two models: RoBERTa on MNLI (chosen) and BERT on SQuAD |
| `judge.py` | packets for the blind readers, and their answers put together |
| `orders.py` | what each arm needs to order the candidates, read without labels |
| `freeze.py` | records every input (`frozen.json`) and stops a run on anything else |
| `result.py` | the measures and the decision |
| `direction.py` | the separate test of who did it to whom (`direction.json`, `direction_2.json`) |
| `run/` | votes, scores and printed results |

RELEVER's sentences are not stored here, only their ids and hashes. The direction sentences are short quotes from Wikipedia (CC BY-SA), each with its article's title and RELEVER's paragraph id. `run/direction_scores.json` and `run/direction_2_scores.json` hold every statement's score, votes and Prolog answer, and the hashes of the files that made them.
