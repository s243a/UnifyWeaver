# Do the grammar's rule gates help on real sentences?

The test that [PLAN.md](PLAN.md) describes. **Practice is judged, the test is not.** [PRACTICE_RESULT.md](PRACTICE_RESULT.md) has what the practice reading gave. The penalties are picked from it, once. Nothing of the test is read or scored, and BERT hasn't been run on it.

| File | What it does |
|---|---|
| `gather.py`, `wordnet.py` | Part A: find clauses in the Wikipedia corpus, and say what kind each word is (spaCy's tags, WordNet 3.0's first meaning) |
| `readings.pl` | SWI-Prolog reads each with the bounded grammar |
| `draw.py`, `items.json` | The 2,863 clauses drawn by hash, without their text, and which verbs are held back together |
| `sets.txt`, `pairs.py`, `pairs.json` | Part B: the 240 written sentences, each with exactly two readings by SWI-Prolog |
| `CODEBOOK_A.md`, `CODEBOOK_B.md`, `packets.py` | What a judge is told, and how a reply must look |
| `arms.py`, `score.py`, `score_pairs.py`, `settings.json` | The arms, the scoring, and when to stop instead |
| `packets.json` | Hashes of practice's packets. The test's are pinned with the freeze, and can't be written before |
| `calibrate.py` | The whole procedure on planted answers |
| `fit_bert.py`, `ask.pl` | How well each of the two fits the blank, and John's questions as blanks in templates. For practice |
| `reading.py`, `practice.py`, `READING.md` | Sends each packet to one new session with a receipt, checks the receipts, and ties the penalties to them |
| `calibrate_settled.py`, `CALIBRATION.md` | The calibration again, with the settled penalties, and what stops us |
| `vectors.py` | The numbers of practice's sentences, and the penalties from them, on the machine that has the model. Ran once, don't run it again |
| `rebuild.py`, `places.json` | Practice's packets again from the public corpus, for the PC: only where each sentence is, not what it says |
| `replay.py` | Would the logs of earlier readings have passed the checks on logs? |
| `test_gates_test.py`, `test_reading.py` | Tests, all on made-up answers |

```bash
pip install spacy==3.8.21 numpy && python3 -m spacy download en_core_web_sm     # 3.8.0
git clone https://github.com/airbagdeer/relever                                 # ed075c6, CC BY-SA
# WordNet: packages/corpora/wordnet.zip of nltk_data, hash in wordnet.py
W=...                                                                           # a folder outside any repository
python3 gather.py find relever/data/corpus $W && python3 gather.py words $W wordnet.zip    # 2 minutes on 4 cores
swipl readings.pl $W/words.jsonl $W/readings_0.jsonl
python3 draw.py $W && python3 pairs.py                                          # the same items.json and pairs.json
python3 test_gates_test.py                                                      # seconds; needs swipl and torch for all of them
```

## What came through

| | Clauses |
|---|---:|
| found with only words that the grammar has a place for, and of a shape that is wanted | 161,450 |
| whose tags could fit | 8,066 |
| read by the grammar, each in exactly one way | 8,034 |
| left after the limits for each verb and article, and without near-copies | 2,863 |
| with one gated rule, used once, and one verb: practice / test | 481 / 1,986 |
| with two verbs: practice / test / judged with the test, trained on and never scored | 17 / 239 / 140 |

## Still to settle before a judge reads anything

- Whether Kimi or Grok settles what the first two differ on: John picks. `reading.py` can run either, and a setup on the PC has to show that it starts clean.
- The script that sends the packets is `reading.py`, adapted from [#4753](https://github.com/s243a/UnifyWeaver/pull/4753). [READING.md](READING.md) has the steps and what dot is asked to look at before anything is sent. It has only been rehearsed with made-up replies.
- Where the embedding of a sentence runs: on John's PC, with `vectors.py`, because the cloud can't download the model. So does BERT, later.
