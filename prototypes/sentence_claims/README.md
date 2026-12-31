# What a sentence claims

**Scored once, on Dec 27, 2026, with rules frozen before their author saw a test pair. All three pass marks are met: 289 of 333 directions right, against 220 for the role check.** It's a result about short made-up sentences, not real text. On [real sentences](real/README.md) the same frozen rules stay careful, 7 wrong yes or no answers in 408 against 96 for events, but they miss too many answers, and that test fails.

"Alice said that the dog chased the cat" doesn't claim that the dog chased the cat. "The dog failed to catch the cat" claims that it didn't. The [role and voice scoring](../role_voice_scoring/README.md) found that about half of what the role check still gets wrong is of this sort. This step marks each event in a sentence:

| Mark | Meaning | Example, for *chase* |
|---|---|---|
| `pos` | Claimed | The dog managed to chase the cat. Alice didn't know that the dog chased the cat. |
| `neg` | Denied | The dog left without chasing the cat. Nobody chased the cat. |
| `none` | Only mentioned | Alice said that the dog chased the cat. The dog wanted to chase the cat. |

"The dog did not chase the cat because the guard shouted" has two readings, so it gets two sets of marks. If they lead to different answers, the answer is `depends`.

## How it works

- **[`read.py`](read.py)** takes spaCy's parse, and finds who did what.
- **[`claims.pl`](claims.pl)** marks the events, from the outside in, and compares two sentences event by event. Prolog rules, nothing trained.
- **[`claim_words.pl`](claim_words.pl)** says what outer words do: *noticed that* takes its clause as fact, *failed to* denies it, *forgot to* denies it and *did not forget to* claims it.

**A word that isn't in the table claims nothing about its clause.** So a gap in the table by itself leads to `open`, not to a conflict. A wrong parse or another rule can still lead to a wrong answer.

```bash
python3 read.py "Nobody noticed that the dog had left without eating."   # shows the marks
```

It doesn't know that *met* works both ways or that two people can't both be older. It doesn't work out who *it* is.

## Result

| Right out of | Always open | Words | Roles | Events | Claims | Trained model |
|---|---|---|---|---|---|---|
| All with one answer (333) | 146 | 204 | 220 | 250 | **289** | 251 |
| Answer is yes (95) | 0 | 62 | 52 | 73 | 71 | **88** |
| Answer is no (92) | 0 | 58 | 58 | 76 | 74 | **90** |
| Answer is open (146) | 146 | 84 | 110 | 101 | **144** | 73 |
| Says yes or no, and is wrong | 0 | 99 | 61 | 61 | **4** | 75 |
| Answer is depends (19) | 0 | 0 | 0 | 0 | 11 | 0 |

- **Claims against events: 61 fixed, 22 broken, so 39 more right.** The 95% range over families is 13 to 67.
- **The gain is in knowing when a sentence doesn't settle something.** It is right on 144 of the 146 `open` directions. It is not better than events at finding a `yes` or a `no`: 71 and 74, against 73 and 76.
- **It almost never says a wrong yes or no:** 4 times, against 61 for the role check. When it does say yes or no, it is right 145 of 149 times (97%), against 149 of 210 (71%) for events. The price is that it finds 145 of the 187 yes and no answers, against 149. The trained model finds 178.
- **By kind,** the most is gained on *nobody, never, not true*, *wished or tried* and *settles the action*. On what "not" reaches it does no better than events, and worse than the trained model (10 against 16 of 18).
- **Gemini gave the same answer on 351 of the 352 directions.** Leaving that one out, or using Gemini's answer, changes no count by more than one.

The full counts are in [`test/run/result.txt`](test/run/result.txt).

### The 44 misses

Sorted by reading them after the run. That describes them, and doesn't prove what causes each.

| Misses | What the pairs turn on |
|---|---|
| 13 | Saying less inside *said*, *tried*, *might*: "said that the monkey stole the purse" should settle "said that the purse was stolen" |
| 6 | "wrongly believed", "correctly suspected" |
| 5 | "without cheating": spaCy's parse doesn't lead to the rule for *without*. 2 of the 4 wrong answers |
| 4 | "if P, Q" against "P, but not Q" |
| 4 | "did not ... because ..." against the same sentence without "not": it answers `depends`, but both readings rule the other out |
| 4 | "lit the stove but not the lantern" |
| 3 | "somebody failed to": the other 2 wrong answers |
| 3 | "beat", a verb both sides can't win |
| 2 | "none of", "not all" |

Of the 19 `depends` directions, the 8 missed are "did not lock the gate to annoy the hunter" and "all the tourists did not board", two ambiguities that no rule covers.

**Nothing was fixed after the run.** These pairs have now been read, so a repaired version needs new ones.

## The test

176 new pairs in 44 families, 4 families for each of 11 kinds, in [`test/pairs.jsonl`](test/pairs.jsonl). Each pair is asked in both directions: 333 directions with one answer (95 yes, 92 no, 146 open) and 19 `depends`.

- **The rules' author had not read them when the rules were frozen.** One Claude session wrote the rules. A second wrote the pairs from [`WRITER.md`](test/WRITER.md), without seeing the rules. Its report did mention one thing: that it had answered one ambiguous family that `RULES.md` doesn't cover "by analogy with rule 5". No rule was added for that. After the freeze, two of the plain pairs were printed by accident while the list for Gemini was being made.
- **Two more Claude sessions answered blind**, in different orders, and gave the writer's answer on all 176. They are the same model as the writer, so that is weak evidence. dot read 56 of the pairs and found no clear mistake. Gemini then answered [`test/for_gemini.txt`](test/for_gemini.txt), a list without the answers, before the run. John passed it on, and it named no version. No person has checked the pairs.
- **The practice pairs are not a test.** [`practice.tsv`](practice.tsv) has 169 pairs that the rules were tuned on until all came out right. On the 127 role and voice pairs, whose answers were also known, the step gets 220 of 254 directions, against 181 for the role check.

| Arm | What it uses |
|---|---|
| Always open | Nothing |
| Words | Content words and negation, as before |
| Roles | The word rule and spaCy roles, unchanged from the first scoring |
| Events | This step's event-by-event comparison with the marks left out: every event counts as claimed, or as denied if it has its own "not" |
| Claims | The whole step |
| Trained model | RoBERTa-large trained on MultiNLI, as before |

**Events is the main comparison.** Claims against roles also changes how sentences are compared. Events leaves out the marks, and with them the inner events of *said* or *tried*, second readings, and what the claims leave out ("probably", "because"). So claims against events shows what that whole bundle adds, not the marks alone.

Pass marks, set before the run:

1. Claims gets more directions right than events, and the whole 95% range over families is above 0.
2. Claims gives fewer wrong `yes` or `no` answers than roles.
3. On the plain pairs, claims is at most 2 directions behind events.

`depends` is counted apart, since only claims can answer it. **The writer's answers decide.** Two more counts, one without the directions Gemini disputes and one with Gemini's answers instead, only show whether that choice matters. No pair is changed after the run.

One run, and it's refused if anything in `test/inputs.json` changed. The 95% range is about this set, which was built to have 4 families of each kind. Even a pass is about short made-up sentences, not real text.

```bash
python3 test_claims.py                 # practice pairs, and unknown words
python3 score_test.py check MNLI       # inputs and counts, no answers
python3 score_test.py run MNLI         # refused, since test/run exists
python3 score_test.py repeat MNLI      # do today's rules give the same answers?
```

Setup is the same as for the [first scoring](../role_voice_scoring/README.md#run-it).
