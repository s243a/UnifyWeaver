# Scoring the role and voice pairs

**Status: plan. Nothing scored yet.**

Does knowing who did what help tell when two sentences say the same thing? This scores a few ways of comparing sentences on the 127 made-up pairs in [`role_voice_pairs.pl`](../../tests/fixtures/role_voice_pairs.pl).

It's a check that a mechanism works, not evidence about real text. The answers are public, and the rules here were written by a Claude session that had read them. That makes it a regression check, not an unseen test.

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
- `inputs.json` pins the pairs, the code, the models and the package versions. Scoring stops if any of them differs, and it won't overwrite an earlier run.
- One run, and no new pass mark after it. If a bug turns up later, both results are kept.

dot checked this plan before the run and asked for the pins, the safe weight file and the extra counts.

## What to expect

Written before the run. The word rule should get every swapped pair wrong, since swapping keeps the words. The role check should fix most of those, and break the verbs that work both ways ("met", "is married to"). It can't help with what Alice said, what "not" reaches, days or pronouns.

## Run it

```bash
pip install spacy==3.8.21 numpy==2.5.5 onnxruntime==1.32.0 tokenizers==0.23.3 torch==2.16.0 transformers==5.27.1 safetensors==0.8.0
python3 -m spacy download en_core_web_sm   # 3.8.0
python3 test_arms.py                       # sentences and verbs that are not in the pairs
python3 convert_weights.py MNLI            # old pickle to safetensors, checked byte for byte
python3 score.py check MINILM MNLI         # inputs and counts, no answers
python3 score.py run MINILM MNLI
```

`MINILM` is the folder from the [G2 test](../sentence_structure_test/README.md). `MNLI` holds `config.json` and `pytorch_model.bin` (`roberta-large-mnli-*`), and `vocab.json` and `merges.txt` (`roberta-large-*`), from `https://s3.amazonaws.com/models.huggingface.co/bert/`.
