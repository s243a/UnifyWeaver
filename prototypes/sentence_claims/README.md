# What a sentence claims

**Status: rules frozen, test not scored yet.**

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

**A word that isn't in the table claims nothing about its clause.** So a gap leaves the answer `open`. It never makes a conflict.

```bash
python3 read.py "Nobody noticed that the dog had left without eating."   # shows the marks
```

It doesn't know that *met* works both ways or that two people can't both be older. It doesn't work out who *it* is.

## The test

176 new pairs in 44 families, 4 families for each of 11 kinds, in [`test/pairs.jsonl`](test/pairs.jsonl). Each pair is asked in both directions: 333 directions with one answer (95 yes, 92 no, 146 open) and 19 `depends`.

- **The rules' author has not read them.** One Claude session wrote the rules. A second wrote the pairs from [`WRITER.md`](test/WRITER.md), without seeing the rules. Its report did mention one thing: that it had answered one ambiguous family that `RULES.md` doesn't cover "by analogy with rule 5". No rule was added for that.
- **Two more Claude sessions answered blind**, in different orders, and gave the writer's answer on all 176. They are the same model as the writer, so that is weak evidence. No person and no other model has read them yet.
- **The practice pairs are not a test.** [`practice.tsv`](practice.tsv) has 169 pairs that the rules were tuned on until all came out right. On the 127 role and voice pairs, whose answers were also known, the step gets 220 of 254 directions, against 181 for the role check.

| Arm | What it uses |
|---|---|
| Always open | Nothing |
| Words | Content words and negation, as before |
| Roles | The word rule and spaCy roles, unchanged from the first scoring |
| Events | This step's event-by-event comparison with the marks left out: every event counts as claimed, or as denied if it has its own "not" |
| Claims | The whole step |
| Trained model | RoBERTa-large trained on MultiNLI, as before |

**Events is there to be fair.** Claims against roles changes two things at once. Claims against events shows what the marks alone add.

Pass marks, set before the run:

1. Claims gets more directions right than events, and the whole 95% range over families is above 0.
2. Claims gives fewer wrong `yes` or `no` answers than roles.
3. On the plain pairs, claims is at most 2 directions behind events.

`depends` is counted apart, since only claims can answer it. One run. `test/inputs.json` holds the digests. Even a pass is about short made-up sentences, not real text.

```bash
python3 test_claims.py                 # practice pairs, and unknown words
python3 score_test.py check MNLI       # inputs and counts, no answers
python3 score_test.py run MNLI         # once
python3 score_test.py repeat MNLI      # do today's rules give the same answers?
```

Setup is the same as for the [first scoring](../role_voice_scoring/README.md#run-it).
