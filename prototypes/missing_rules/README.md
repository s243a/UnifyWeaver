# Which grammar rules does our parser need first?

The bounded grammar (`src/unifyweaver/grammar`) reads four sentence patterns. John asked which rules it needs before it can read Wikipedia. spaCy parses 4,000 Wikipedia sentences, one per article, and each word is put down to the rule that would read it. Every word counts as known, so this is about grammar only. Nothing here changes the grammar.

```bash
python sample.py RELEVER_DIR sentences.json      # about 40 seconds
python count.py sentences.json                   # whole sentences, about 20 seconds
python events.py sentences.json                  # one action at a time, about 20 seconds
```

2,857 of the 4,000 have a subject and a verb. The rest are mostly references and headings.

## Reading whole sentences (`run/result.txt`)

- **None can be read today.** The typical sentence needs 7 rules that we lack.
- **It takes 17 or 18 new rules to read half of them.** The first 10 read only 14%.
- **The most needed:** names (91% of sentences), a phrase on a verb such as *in Milan* (75%), a phrase on a noun such as *of Peru* (71%), numbers and dates (48%), lists (44%).
- **Such phrases bring ambiguity.** The median sentence has 3, and each can hang on the verb or on an earlier noun, so the number of readings grows fast.
- 65% of the sentences are longer than the grammar's limit of 16 words.

## Skipping what isn't known (`run/events.txt`)

Suppose a rule may skip words it doesn't know and read one action at a time: who, did what, to whom. The 2,857 sentences hold 6,507 actions. In the order that starts with one plain clause:

| Rules, added one after another | Actions that could be read |
|---|---|
| Skipping, names, pronouns | 9% |
| *is* and *was* | 18% |
| Passive without *by* | 24% |
| Verbs without an object | 31% |
| Present tense, helper verbs | 40% |
| Short clauses on a noun (*a scheme based in Milan*) | 49% |
| Subordinate clauses, two predicates | 70% |
| *Who*, *which* and *that* clauses, verb with a verb, *said that* | 95% |

So seven simple rules and skipping reach 40% of the actions, where ten rules reach 14% of the whole sentences. A place or a time is not counted as part of an action here.

## Limits

- This is an upper bound. It says that the rules exist, not that the parser would choose the right reading, and skipping can join words that don't belong together.
- spaCy's parse is taken as right. It makes mistakes, above all on where a phrase hangs.
- The rule names are ours. One of them, such as *names* or *subordinate clauses*, may take several Prolog rules.
- The order was chosen on half of the sentences, and coverage counted on the other half.
