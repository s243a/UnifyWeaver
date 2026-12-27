# Scoring the role and voice pairs

**Scored once, on Dec 26, 2026: the check passes.** Adding roles to a word rule fixes 37 directions and breaks 6. **36 of the 37 are the swapped pairs, which repeat the same three patterns in six scenes.** Outside them roles fix 1 and break 6. So this shows that the check does its one job, not that it understands language better.

Does knowing who did what help tell when two sentences say the same thing? This scores a few ways of comparing sentences on the 127 made-up pairs in [`role_voice_pairs.pl`](../../tests/fixtures/role_voice_pairs.pl).

It's a check that a mechanism works, not evidence about real text. The answers are public, and the rules here were written by a Claude session that had read them. That makes it a regression check, not an unseen test.

## Result

| Right out of | Always open | Words | spaCy roles | Our parser | Written roles | Trained model |
|---|---|---|---|---|---|---|
| All (244) | 111 | 150 | **181** | 162 | 178 | 147 |
| Swapped roles (36) | 36 | 0 | **36** | 12 | 36 | 0 |
| Voice (24) | 0 | 24 | **24** | 24 | 24 | 24 |
| Both sentences read by our parser (24) | 17 | 9 | 21 | 21 | 21 | 8 |

The full counts are in [`run/result.txt`](run/result.txt), and every answer is in `run/answers.jsonl`.

- **Roles do the job they are for.** Words alone call every swapped pair the same claim or a conflict. With spaCy's roles all 36 come out right, and no voice pair is lost.
- **On the 12 pairs our parser can read, it gives the same answers as spaCy**, all 24 of them. That says nothing about sentences it can't read.
- **The written roles score 178, spaCy's 181.** They are flattened on purpose, so this is not a limit on what better parsing or meaning could do.
- **The trained model says `no` on 35 of 36 swaps** and gets every voice pair right. Swapped roles are `open` under this set's rule 3, and MultiNLI's labellers were not given that rule. A difference in rules would explain it, but this run can't show the cause.
- **On these sentences the vector scores the swap closer than the change of voice** in 10 of 12 comparisons (mean cosine 0.982 against 0.964).

### Where the role check still fails

All 63 misses of the spaCy arm. The grouping describes the pairs. It isn't a test of what causes each miss.

| Misses | What the pairs turn on |
|---|---|
| 6 | Verbs that work both ways: "met", "shook hands". These are the 6 that roles broke. "Is married to" survived, though I expected it to break |
| 10 | Orders that can't both hold: "beat" in one final, "older than", "arrived before". 6 of them also need the extra fact |
| 17 | Said, denied, knew, if, wanted, failed to: the words are there, but the sentence doesn't claim them, or claims the opposite |
| 14 | What "not" reaches: "Because the guard shouted, the dog did not chase the cat." |
| 4 | Days, and "never" |
| 12 | Two dogs, two Sams, "Sam is the nurse": they need the extra fact, which no arm sees |

All 18 directions with an extra fact are wrong for every word and role arm: 6 in the second row and the 12 in the last.

The trained model gets all 16 single-answer directions about what "not" reaches, where the role check gets 2. The largest group left, 31 of the 63, is about which part of a sentence is claimed and which is denied.

## What is compared

Each pair is asked in both directions: if sentence 1 is true, is sentence 2 `yes`, `no` or `open`?

| Arm | What it uses |
|---|---|
| Always open | Nothing. The most common answer |
| Words | Which content words a sentence has, and whether it is negated ([`arms.py`](arms.py)). More than a bag of words: under "not", saying less settles saying more |
| spaCy roles | The word rule, but `yes` or `no` becomes `open` if a verb's doer or acted-on differs. Roles come from [`parse_roles.py`](../sentence_structure_test/parse_roles.py), written for the G2 test and unchanged |
| Our parser | The same check with roles from the [bounded grammar parser](../../src/unifyweaver/grammar/README.md). It reads 15 of the 116 sentences and both sides of 12 pairs. Elsewhere this arm is the word rule |
| Written roles | The same check with the roles written in the fixture. Shows what the check does when no parser gets in the way. Not perfect understanding: it pools both readings of a sentence, and events inside other events |
| Trained model | RoBERTa-large trained on MultiNLI, which people labelled for this kind of question. Not tuned here |

The cosine of the two sentence vectors (MiniLM) is reported apart. It has no direction, and a cut-off would have to be fitted on these pairs.

## How it is counted

- All 127 pairs stay in: 254 directions, 244 with one answer (71 yes, 62 no, 111 open) and 10 `depends`. No arm can say `depends`, so those 10 count for nobody. What each arm says there is listed, also without `unclear_it_dog`.
- Results are given by answer, group and scene, for pairs with both directions right, and for *same claim* and *conflict* apart. The six scenes repeat nine pairs, so they are not separate samples, and no error bars are given.
- No arm sees the extra fact that 9 pairs come with ("There are two dogs"). The main comparison is given with and without them.
- **Main comparison:** spaCy roles against words, as directions fixed and broken out of 244.
- **Mechanism check:** passes if spaCy roles gets at least 30 of the 36 swapped-role directions and at least 22 of the 24 voice directions. Both are needed: "always open" gets all 36 and none of the 24.
- `inputs.json` holds the digests of the pairs, code, models and package versions used in the run.
- One run, and no new pass mark after it. If a bug turns up later, both results are kept.

dot checked this plan before the run and asked for the pins, the safe weight file and the extra counts.

## What to expect

Written before the run. The word rule should get every swapped pair wrong, since swapping keeps the words. The role check should fix most of those, and break the verbs that work both ways ("met", "is married to"). It can't help with what Alice said, what "not" reaches, days or pronouns.

## Run it

```bash
pip install spacy==3.8.21 numpy==2.5.5 onnxruntime==1.32.0 tokenizers==0.23.3 torch==2.16.0 transformers==5.27.1 safetensors==0.8.0
python3 -m spacy download en_core_web_sm   # 3.8.0
python3 test_arms.py                       # sentences and verbs that are not in the pairs
python3 score.py check MINILM MNLI         # still the same pairs, roles, models and versions?
python3 score.py repeat MINILM MNLI        # does every arm still give the same answers?
```

`run/` was written once, at commit `c0d596c9f`, and these commands only read it. Code can change afterwards. `check` names the files that did, and `repeat` shows whether an answer changed. Both stop if the record itself was edited, going by the digests in `run/receipt.json`. The parser changed soon after the run (#4633), with the same roles for every sentence here and the same 254 answers.

`MINILM` is the folder from the [G2 test](../sentence_structure_test/README.md). `MNLI` holds `config.json` (`roberta-large-mnli-config.json`), `vocab.json` and `merges.txt` (`roberta-large-*`) from `https://s3.amazonaws.com/models.huggingface.co/bert/`, and `model.safetensors`.

The weights there are only published as an old pickle, a format that can run code when it's opened. They were converted once on a throwaway cloud machine by [`convert_weights.py`](convert_weights.py), and [`conversion.json`](conversion.json) holds the digests. **Don't run the converter on your own computer.** Its reader allows tensors only. The converted file has the same tensor under every name, as that reader sees them, and a second pass that unpickles nothing found the same bytes.
