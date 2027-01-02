# Seven grammar rules that read one action at a time

`../missing_rules` found that no Wikipedia sentence can be read whole by the bounded grammar, but that seven simple rules could read many of the actions in it if they may skip the rest. John asked for those rules. They are in `clauses.pl`, in a grammar of their own. `src/unifyweaver/grammar`, which the GPU parser uses, is not changed.

```bash
export WNDB=<WordNet 3.0 folder>
python check.py sentences.json            # against spaCy, a few seconds
python check.py sentences.json --tags     # spaCy says which use each word has
python -m pytest test_clauses.py
```

## How it reads

`subject, skip, verb group, object`. For "USAID, a governmental agency in Washington, has built 14 clinics" the answer is USAID, built, clinics.

- **The seven rules:** names, pronouns, *is* and *was*, passives without *by*, verbs without an object, present tense, helper verbs. Passives with *by* were there before.
- **Skipping falls back in order:** nothing, then phrases like *of Peru*, then whatever stands between two commas or in brackets.
- **Every use of a word is tried.** `words.py` gives the uses without looking at the sentence: *plans* is a noun or a verb, with the share of each from WordNet's counts.
- **Each reading has a strength:** the share of its rarest word use. The strongest reading wins, and no word is used in two ways.

## Result (`run/test.txt`, `run/test_tags.txt`)

1,439 new Wikipedia sentences with 3,242 actions. The rules were written on other sentences and frozen in commit `eda479c62` before this one run.

| | From the words alone | Told each word's use |
|---|---|---|
| Of what they read, the same as spaCy | 72% of 1,682 | 83% of 1,503 |
| Of the 1,311 actions within the seven rules, read the same | 65% | 69% |
| Of all 3,242 actions, read the same | 37% | 39% |

- *The same* means the same verb, subject and object.
- **By hand:** Claude read 80 of the answers without seeing spaCy's, and 67 were right (`run/hand_read_80.json`). spaCy agreed with 63 of the 80. Nobody else has checked these.
- **Strength helps only at the low end.** Below 0.3, 37% agree with spaCy. From 0.9, 81% do.
- **The word's use is the biggest single cause of wrong readings.** *Fuel tanks* was read as fuel that tanks. Telling the parser each use takes away about 40% of the disagreements.
- Other causes: a list as the subject (*T17, T15 and T16 were moved* gives T16), an adjective before a skipped word (*is an American multinational company* gives American), and *that* clauses.
- **Speed:** about 1 second for the 1,439 sentences, on four CPU cores.

## Mended on sentences that people parsed

`../one_model/check_treebank.py` compares the readings with a treebank, so spaCy can be wrong there too. On 800 sentences of the GUM treebank (biographies, travel, textbooks, news, academic) the rules missed most often where:

- a clause is reported without *that*: *scholars believe it was a city*
- a number stands before the object (*ninety-one steps*, *about 18% of it*), or is the object (*saved 200*)
- a small word goes with the verb: *opened up possibilities*, *loaded down by*
- a name has an explanation between commas: a wrong reading that joined on with the comma alone had won and left nothing
- a passive goes on with *by* or an object: the shorter reading without it had won
- the verb takes a time: *spent ten years*, *died last year*

Two gaps are left on purpose, and `test_clauses.py` pins the first: no clause is read right after a relative clause's verb unless it is a verb of saying (*the man who heard birds sing smiled*), and the verb after two joined relative clauses goes to the noun beside it (*the dog that barked and chased cats slept*).

They are mended in `clauses.pl` and `words.py`, and only the `all` rules use them. `words.py` also took *undertook* and *underwent* for participles. What it gave on other sentences is in `../one_model/README.md`. **The older tables here and in the other folders were made before this** and aren't run again.

## Limits

- spaCy is the yardstick for the big numbers, and it makes mistakes too. In the *told* column it also gives the uses, so that column favors agreement.
- Prepositional phrases are skipped, so a place or a time isn't reported.
- A name such as *Santander Cycles MK* is taken from its capitals.

# Letting BERT score each word's use

John's *Star went to the store*: the sentence says which use a word has. BERT gives each use a share, and the rules, unchanged, read the strongest reading. Only uses that the word table allows can win.

```bash
export BERT_DIR=... WNDB=...
python bert_uses.py sentences.json sentences.pt               # some minutes on a CPU: every word with several uses is hidden once
python use_layer.py fit.json fit.pt layer.pt                  # seconds. fit.pt comes from bert_uses.py with --states
python choose.py sentences.json sentences.pt run/use_layer.pt
python -m pytest test_uses.py
```

- **Filling the blank:** BERT hides the word, and the uses of the words it guesses are the vote. Nothing is trained.
- **A small layer** (7,690 numbers) on BERT's 8th layer, taught by words with one use only. *Committee* can only be a noun and *wrote* only a past verb. Nobody labelled anything, and spaCy's tags are not used. This is John's "the word also may imply the type".
- **Both** multiplies the two, and WordNet's share of each use.

1,467 more new sentences, looked at once after commit `b91ccd9b2` (`run/test_uses.txt`):

| | Right use, of 6,749 words with several | Of what the rules read, the same as spaCy |
|---|---|---|
| WordNet's shares alone | 70% | 70.5% of 1,715 |
| BERT fills the blank | 85% | 73.6% of 1,657 |
| The small layer | 86% | 75.9% of 1,588 |
| **Both** | **87%** | **77.4% of 1,583** |
| Told the use by spaCy | 100% | 83.8% of 1,502 |

- **BERT closes about half of the gap** to being told each use.
- **It mostly takes wrong readings away.** The share of all actions that are read the same hardly moves: 35.4% to 35.9%.
- **By hand:** Claude judged 100 readings that only one of the two methods gave, without seeing which. Of those from BERT, 21 of 28 were right. Of those from WordNet alone, 16 of 72 were (`run/hand_read_100.json`). Nobody else has checked these.
- **On practice sentences**, teaching the layer from spaCy's tags instead was only 1 point better at the actions, and letting it teach itself on the other words didn't help.
- *Right use* is measured against spaCy's tags.
- The layer is small enough to sit in the one PyTorch model of `../trained_heads`. Filling the blank costs one pass of BERT per hidden word, about 4 to 5 per sentence.

# Six rules that join clauses

They sit in the same `clauses.pl` and are used with `-- all`. The seven rules alone still give the results above.

```bash
python joined.py sentences.json sentences.pt      # a minute or less
```

| Rule | Example |
|---|---|
| Short clause on a noun | a scheme *based in Milan*, a report *detailing costs* |
| *Who*, *which*, *that* | the cat *that ran*, a bowl *which Dakota won* |
| Two predicates | she ran *and won*, was built *and opened* |
| Verb with a verb, or a purpose | began *to run*, left *to study law* |
| Subordinate clause with no subject | *after finishing his tour*, Dylan ... |
| *Said that* | he said *that the company was old* |

**Borrowing.** A clause with no subject takes the one of the action before it. If the verb before it acts on its object, as in *allows owners to sell*, it takes that object. If nothing comes before, it takes the next subject.

**The yardstick.** spaCy leaves *won* in *she ran and won* without a subject. `joined.py` follows its tree to the subject that is meant, and doesn't score the subject where the tree doesn't say.

1,456 new sentences with 3,210 actions, looked at once after commit `984f99a67` (`run/test_joined.txt`). BERT scores the word uses in the first two rows:

| | Read | Of those, the same as spaCy | Of all actions, read the same |
|---|---|---|---|
| Seven rules | 1,545 | 78.3% | 37.7% |
| **With the six** | 2,658 | 75.7% | **62.7%** |
| With the six, told each use by spaCy | 2,567 | 80.5% | 64.4% |

- **The six rules bring many more actions at a small cost in accuracy.**
- **They are less reliable than the seven.** Claude read 80 of their readings without seeing spaCy's, and 59 were right (`run/hand_read_joined_80.json`). Nobody else has checked these.
- **Half of the disagreements are about the subject.** *The department is overseen by the Governor, acting as superintendent* gives the department and not the Governor. *And won* agrees in 90 of 165 and *-ing* clauses in 148 of 237, against 369 of 432 for a plain verb with an object.
- A fixed rule picks the nearest candidate. Which noun or verb a clause belongs to often depends on meaning.

# Attention votes on whose clause it is

About half of the disagreements above are about the subject. John asked to let attention choose it. For each joined clause, every noun, name and pronoun in the sentence is a candidate:

`score(noun) = 2 if the rule picks it + sum over 288 of weight * log(attention + 0.001) + five facts from the grammar`

The 288 are BERT's 144 heads, from the verb to the noun and back. They start at 0, so it starts as the borrowing rule, and training decides how far attention may overrule it. A softmax gives the trust.

```bash
python whose.py sentences.json sentences.pt clauses.pt                  # BERT once per sentence
python whose_train.py practice.pt [more.pt] run/whose.pt                # seconds
python whose_test.py sentences.json clauses.pt run/whose.pt
```

The heads learned from spaCy's subjects in 1,863 joined clauses, so unlike the small layer above, this one has a teacher. In practice the facts from the grammar added nothing.

1,427 new sentences, looked at once after commit `238ec1b64` (`run/test_whose.txt`):

| | Same subject as spaCy, 917 joined clauses | Same reading as spaCy, of all that is read |
|---|---|---|
| The borrowing rule | 77.4% | 76.1% |
| Attention votes | 81.7% | 77.3% |

- **It changed the subject in 145 of 1,163 joined clauses.** spaCy names a subject in 98 of them: 56 changes went to it and 17 away from it.
- **By hand it looks better than that.** Claude judged 80 of the changes, seeing both nouns but not which method picked which. Attention's was right in 70, the rule's in 2, and neither in 8 (`run/hand_whose_80.json`). In several of them spaCy has it wrong. Nobody else has checked these.
- **The trust orders the answers:** at 0.9 or more it agrees with spaCy in 442 of 455, and below 0.5 in 34 of 76. It is a share among the nouns on offer, and one of them always wins, so it isn't a calibrated certainty.
- No single head does it. The largest weights are 5-11, 7-2 and 6-4, all small.
- Clauses with *who*, *which* and *that* didn't gain against spaCy: 118 of 155 before and after.
- It still gives *department* for *The department is overseen by the Governor, acting as State Superintendent*, at a trust of 0.89.
