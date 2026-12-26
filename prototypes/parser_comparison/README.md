# Our Prolog parser against spaCy

John's question: can the two be tested against each other, when spaCy gives one tree and Prolog goes through every reading the grammar allows? They can on what both describe: who did what to whom. `roles.pl` and `compare.py` reduce both to rows of *verb, role, noun*, and ask whether spaCy's reading is one of Prolog's.

```bash
python compare.py          # needs swipl and spaCy with en_core_web_md, about 10 seconds
```

2,000 made-up sentences in the four patterns that `src/unifyweaver/grammar` reads (`run/result.txt`):

| Pattern | spaCy gives Prolog's reading |
|---|---|
| The cat chased the dog. | 492 of 512 |
| The dog was chased by the cat. | 500 of 515 |
| The cat went to the store. | 466 of 487 |
| The cat went to the store to buy some smokes. | 413 of 454 |
| All | 1,871 of 1,968 (95%) |

The grammar refused the other 32, because it also saw a construction that it leaves out.

- **Where they differ, the word table usually has it right.** The examples printed are words with two uses, such as *saw*, *cut* and *light*. In *the light saw went to a axe*, spaCy reads *saw* as a helper verb. Prolog tries every use in its table, and only one fits the grammar.
- **Prolog says when a sentence is ambiguous, and spaCy doesn't.** *The giant saw cut wood* gets two readings from Prolog, and spaCy returns one of them or neither.
- **This is a friendly test for Prolog.** The sentences were made from its own patterns and words, so it can read them by design. It reads none of the Wikipedia sentences used elsewhere, where spaCy gives a tree every time.
- Some made-up sentences are odd English (*a axe*, *cut milk*), which may be unfair to spaCy.
