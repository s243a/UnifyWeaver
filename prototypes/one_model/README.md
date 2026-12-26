# One model: BERT, the Prolog rules and the trained heads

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
python -m pytest test_reader.py
```

```
Maria | thanked | driver
he = driver (0.95) | waited | -
company | sold | plant
it = company (0.96) | lost | money
```

spaCy's trained parser isn't used to read. Its fixed splitting rules still cut the text into words and sentences, and its parses taught the subject vote.

## Pronouns: our table against spaCy's

BERT, the heads and their weights are the same. Only the table of nouns differs. The weights were trained with spaCy's tables. Claude labelled 122 new pronouns before either was scored (`pronouns.json`, one run after commit `a4a933648`, `run/test_pronouns.txt`).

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

## What isn't joined yet

- **Prolog runs outside PyTorch,** as a separate program. Its table is fixed for the gradient: a loss on the votes reaches the heads and BERT, but no loss reaches the scores of word uses through the grammar.
- The table holds the strongest readings only, so a wrong reading can't be recovered by a vote.
- *The Oslo Metro is a rapid transit system serving Oslo* gives *Metro is Oslo*: *serving* is read as part of the noun phrase.
