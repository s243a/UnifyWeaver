# One model: BERT, the Prolog rules and the trained heads

`EVIDENCE.md` says what each number rests on, for this folder and the eight beside it.

`../trained_heads` put BERT and a grammar table into one PyTorch model, but the table came from spaCy. John asked to use our own rules instead. `reader.py` does, and joins the other pieces:

1. BERT reads the text once.
2. The small layer from `../clause_rules` scores each word's use. The word table says which uses are possible.
3. Prolog reads each sentence with those uses (`table.pl`, on the rules in `../clause_rules/clauses.pl`) and hands back a table: the actions, and the words that can be a subject or what a pronoun means.
4. BERT's attention heads, from the same pass, vote on the subject of each joined clause and on each pronoun.

```bash
export BERT_DIR=... WNDB=...                     # see ../attention_links and ../fallback_rules
python reader.py "Maria thanked the driver because he had waited. The company sold the old plant after it lost money for years."
python check_pronouns.py RELEVER_DIR pronouns.json
python check_actions.py sentences.json out.json && python check_actions.py --score sentences.json out.json
python check_treebank.py en_pud-ud-test.conllu    # against sentences that people parsed
python time_reader.py out.json                   # how long each step takes, and the GPU memory
python -m pytest                                 # test_table.py and test_rule_loss.py also run in CI
```

```
Maria | thanked | driver
he = driver (0.95) | waited | -
company | sold | plant
it = company (0.96) | lost | money
```

The number beside a noun is its share among the nouns on offer. One of them always wins, so it is not a certainty.

spaCy's trained parser isn't used to read. Its fixed splitting rules still cut the text into words and sentences, and its parses taught the subject vote.

## Pronouns: our table against spaCy's

BERT, the heads and their weights are the same. Only the table of nouns differs. The weights were trained with spaCy's tables. Claude labelled 122 new pronouns before either was scored (`pronouns.json`, one run after commit `9ae8b2d9c`, `run/test_pronouns.txt`).

| | The 300 pronouns used before | 122 new ones |
|---|---|---|
| spaCy's table | 286 right | 116 right |
| Our rules' table | 283 right | 116 right |

The right noun was in our table in all 122. Nobody else has checked the labels.

## Who did what to whom

On the 1,427 Wikipedia sentences of the last test in `../clause_rules` (`run/test_actions.txt`):

| | Of what is read, same as spaCy | All actions read the same |
|---|---|---|
| Separate steps, with BERT also filling each hidden word | 77.3% | 63.4% |
| One model, BERT once | 76.6% | 63.2% |

So one pass of BERT is nearly as good. A paragraph of three sentences takes about 0.06 s in BERT and 0.07 s in Prolog, on a CPU with 4 threads.

### Against sentences that people parsed (`check_treebank.py`)

The tables above take spaCy as the yardstick. Here people are. The rules in `../clause_rules` were mended on 800 sentences of GUM's training part. The sentences below are others: UD English PUD (Wikipedia and news, 920 sentences with a verb that counts) and the same kinds of text in GUM's test part (334 sentences).

| | Verbs missed | Subjects found | Right when it names one | Objects found | Right when it names one |
|---|---:|---:|---:|---:|---:|
| **PUD**, rules before | 373 of 1,994 | 75.8% | 91.7% | 72.8% | 87.9% |
| rules now | 310 | 78.6% | 91.9% | 76.4% | 87.2% |
| spaCy | 39 | 91.1% | 95.2% | 91.5% | 88.6% |
| **GUM test**, before | 155 of 704 | 70.3% | 89.1% | 70.4% | 88.9% |
| rules now | 137 | 73.9% | 90.2% | 72.3% | 88.1% |
| spaCy | 19 | 90.0% | 93.5% | 88.4% | 89.2% |

- **All shares are over the verbs that the treebank has.** They don't charge a reader for what it says about other words. That is counted apart, in `run/treebank.txt`, over the sentences that have a verb that counts (where a reader says two things about one verb, the first counts): actions on a word that is no verb are 23 for our rules and 33 for spaCy on PUD, 9 and 11 on GUM. A subject where the treebank has none (331 and 282 on PUD) can't be judged this way.
- When our rules name a subject they are right a little less often than spaCy. What they lack most is coverage.
- The words of one name count as one phrase, for both readers. With the head itself wanted, subjects found on PUD are 72.5% before, 75.2% now and 87.3% for spaCy.
- *By the city* is not counted as an object. Our rules find 52 of the 86 on PUD, spaCy 61.
- **This is exploring, not a clean one-shot test.** The same sentences were counted three times: with a rough script (and only 320 of the GUM sentences), with a first version of this script (`0654af411`; on PUD subjects 76.9% to 79.6%, misses 373 to 311), and with this stricter one after review. Between the last two, two rules changed because of made-up sentences (`../clause_rules/test_clauses.py`), not because of these. No rule may be tuned on them from here on.
- No sentence was dropped because its words couldn't be placed. 80 of PUD's 1,000 and 97 of GUM's 431 have no verb that counts. File hashes, versions and all counts are in `run/treebank.txt`.
- Treebank licences: PUD is CC BY-SA 3.0, GUM is CC BY-NC-SA 4.0. No sentence of either is in this repository.

## What isn't joined yet

- **Prolog runs outside PyTorch,** as a separate program that lists the readings. PyTorch works out their strength again (next section), so training passes through what the rules found but can't make them find something new.
- The table holds the strongest readings only, so a wrong reading can't be recovered by a vote.
- *The Oslo Metro is a rapid transit system serving Oslo* gives *Metro is Oslo*: *serving* is read as part of the noun phrase.

## Speed and memory (`time_reader.py`)

A timing experiment on made-up texts: 64 paragraphs (256 sentences, 5,264 words, `timing_texts.json`). It says nothing about accuracy and isn't a general speedup.

One run on John's GTX 1660 SUPER (6 GB) and i7-10700KF, 4 CPU threads, at commit `84161e5c9` (`run/gpu_timing.json` is the printed summary, with the hash of the full file). Seconds for all 64 paragraphs, median of 3 trials on the CPU and 7 on the GPU:

| | 1 at a time | 8 | 32 |
|---|---:|---:|---:|
| CPU | 4.89 | 3.94 | 4.54 |
| GPU | 1.17 | 1.01 | 1.00 |
| GPU, half precision | 3.92 | 2.89 | 2.83 |

- **Every trial with timed steps read the same** as the CPU, one paragraph at a time, half precision included. The whole-call times above come from separate calls of the same reader, whose answers aren't kept.
- **At 8 paragraphs at a time the GPU was 3.9 times as fast** as this CPU: about 250 sentences a second.
- **Where that 1.01 s goes, roughly:** BERT 0.54, word pieces to words 0.19, Prolog 0.17 (17%), everything else 0.11. The steps are timed apart, so they don't add up exactly. If Prolog took no time, reading would be about 1.2 times as fast. Prolog runs as four processes side by side, and just starting and stopping one takes about 0.07 s, so part of its share isn't the rules at all.
- **Half precision was 2.9 times slower** on this card, nearly all of it in BERT. The cause wasn't looked for. It does use less memory.
- **Memory for reading** 8 at a time: 516 MiB allocated at the peak, 288 at half precision.
- **Training steps:** every size that was tried fits. The loss is made up and Prolog isn't in these steps. With AdamW on all of BERT:

| Paragraphs | Seconds | Peak allocated, MiB | Peak reserved, MiB | Free on the card afterwards, MiB |
|---|---:|---:|---:|---:|
| 8 | 0.27 | 2,213 | 2,502 | 2,604 |
| 16 | 0.51 | 2,816 | 3,130 | 1,976 |
| 32 | 1.16 | 3,963 | 4,412 | 229 |
| 1 of 425 words | 0.41 | 2,496 | 2,526 | 2,580 |

So 32 leaves little room on this PC. The largest batch that fits wasn't looked for.

What it measures:

- **Reading,** 1, 8 and 32 paragraphs at a time, on the CPU, the GPU and the GPU at half precision. Each step is timed apart, waiting for the GPU after each, and the whole call is timed again with one wait at the end. Every trial's actions and pronouns are compared with the CPU's, one paragraph at a time. A difference at half precision is a result to report. At full precision a number that isn't finite stops the run.
- **Training steps,** 1 to 32 paragraphs and one text of 425 words, with a made-up loss: once forward and backward only, and once in training mode with an AdamW step on all of BERT, which needs more memory. The rate is 0, so BERT doesn't change.
- **Memory:** what PyTorch uses and what it holds, before and at the peak, and what the driver says is free. PyTorch may take what is free at the start less 300 MiB. That limits PyTorch's own store, not everything on the card, and WSL may still page.
- **What runs where:** BERT and the step from word pieces to words are on the GPU. Prolog, the small word-use layer and the votes are on the CPU.
- **Left out:** cutting the text into words and looking up their uses. They are prepared in the file, so the machine needs neither spaCy nor WordNet. The file was written again for PR #4791, where *eleven*, *thirty* and *sixty* became numbers; the run above used the one at its own commit.
- The made-up sentences are a little easier for Prolog than Wikipedia's: 0.7 ms each against 0.9 ms.

For three short sentences Prolog is about half, because one word through it already takes 0.06 s.

## Training through the rules (`rules_train.py`, `rule_loss.py`)

For training, Prolog lists the readings of a sentence and the word uses that each one rests on (`table.pl -- readings`). PyTorch works out a reading's strength again as the smallest share among those uses, so a loss on readings reaches the shares and the small layer behind them.

For each verb: `loss = -log(strength of the right readings / strength of the listed readings and of "not a verb here")`, with strengths to the power 0.25.

**What is learned, and what isn't:**

- The strengths of a fixed list of readings are differentiated. Prolog's search isn't, and no rule is learned.
- The list leaves out word uses with a share below 0.003 and readings with a strength below 0.001.
- Only the word-use layer was fitted here, 7,690 numbers. BERT, the heads and the rules stayed as they were. When reading, the shares go to Prolog as plain numbers.
- The answers are spaCy's: who did what to whom. No word's use is given.
- The fixed discounts and caps that Prolog applied when it listed the readings stay fixed too. The strengths equal Prolog's at the start of training. They were not compared with a fresh search at each step.
- Where no reading says the answer, all of them count as right. That is a weaker lesson: only that the word is a verb.
- A subject that a clause borrows isn't checked in training, only its object.

```bash
python rules_train.py /tmp/rules_layer.pt practice.json practice.pt sentences.json sentences.pt ...     # about a minute
python check_actions.py sentences.json out.json --layers /tmp/rules_layer.pt /tmp/rules_layer_told.pt      # or the pinned ones in run/
python check_actions.py --score sentences.json out.json
```

### Result

One run on 1,468 new sentences after commit `877e1f678` (`run/test_rules_2.txt`). spaCy finds 3,255 actions in them. **spaCy is both the teacher and the yardstick, so this is agreement, not accuracy.**

| Word-use layer | Actions read | Same as spaCy, of all 3,255 | Same as spaCy, of those read | No such action in spaCy, of those read |
|---|---|---|---|---|
| Before | 2,661 | 63.3% | 77.5% | 5.4% |
| Trained on spaCy's word tags | 2,678 | 64.3% | 78.2% | 5.2% |
| Trained through the rules | 2,606 | 64.7% | 80.8% | 2.3% |

- **It gains in both columns over the layer it started from,** by 1.4 points of all actions and 3.3 points of those read. Part of the second gain is that it reads fewer.
- **Against training on the tags, the gain over all actions is only 0.4 points.** What differs is that fewer of its readings have no counterpart in spaCy.
- The second row is a layer *trained* on tags. It is not given any tag when it reads.
- **These rows compare whole training recipes, not one loss with another.** Training through the rules starts from the layer as it was, keeps its normalization, uses L-BFGS and is pulled back to that start. Training on tags starts afresh, with its own normalization, AdamW and a pull to zero. A comparison with the same start and optimizer, on new articles, is still to do.
- **By hand:** it changed 244 readings. Claude judged 80 without knowing which was which: after is better in 50, before in 15, and 15 are unclear (`run/hand_rules_2_80.json`). This is a look at the changed readings only, by the agent that built it. It isn't an accuracy, and nobody else has checked it.
- *The committee plans the attack and cut the ropes*: *cut* went from mostly base form to 92% or more past form.
- Pronouns didn't change: 116 of 122 (`run/test_pronouns_rules_layer.txt`).

### The first version had a mistake

dot doubted a test that let a strength match *any* reading. It hid that PyTorch's strength was wrong in 16% of the readings: after a helper (*was built*, *has played*) the grammar adds the past form's share to the participle's, and PyTorch didn't. The test now compares reading by reading. With the right strengths, the layer also stopped telling *has played* from *played*, and the cut at a share of 0.03 then threw the participle away. `reader.py` now keeps it while the past form stays.

The first version's run (12,000 to 14,000 in `EVIDENCE.md`, `run/test_rules.txt`, `run/hand_rules_80.json`) is kept for the record: 61.1% to 62.7% of all actions, 75.2% to 79.5% of those read. The layer in `run/` is the second one, so that run can only be repeated at commit `7253d183f`.

`reader.py` now uses the layer trained through the rules.
