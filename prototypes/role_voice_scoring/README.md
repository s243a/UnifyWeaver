# Scoring the role and voice pairs

**Status: plan. Nothing scored yet.**

Does knowing who did what help tell when two sentences say the same thing? This scores a few ways of comparing sentences on the 127 made-up pairs in [`role_voice_pairs.pl`](../../tests/fixtures/role_voice_pairs.pl).

It's a check that a mechanism works, not evidence about real text. The answers are public, and the rules here were written by a Claude session that had read them. That makes it a regression check, not an unseen test.

## What is compared

Each pair is asked in both directions: if sentence 1 is true, is sentence 2 `yes`, `no` or `open`?

| Arm | What it uses |
|---|---|
| Always open | Nothing. The most common answer |
| Words | Content words and whether the sentence is negated ([`arms.py`](arms.py)) |
| Words + spaCy roles | The same, but `yes` or `no` becomes `open` if a verb's doer or acted-on differs. Roles come from [`parse_roles.py`](../sentence_structure_test/parse_roles.py), written for the G2 test and unchanged |
| Words + our parser | The same check with roles from the [bounded grammar parser](../../src/unifyweaver/grammar/README.md). It reads 15 of the 116 sentences and both sides of 12 pairs. Elsewhere this arm is the word rule |
| Words + written roles | The same check with the roles written in the fixture: the best this check can do with perfect roles |
| Trained model | RoBERTa-large trained on MultiNLI, which people labelled for this kind of question. Not tuned here |

The cosine of the two sentence vectors (MiniLM) is reported apart. It has no direction, and a cut-off would have to be fitted on these pairs.

## How it is counted

- All 127 pairs stay in: 254 directions, 244 with one answer (71 yes, 62 no, 111 open) and 10 `depends`. No arm can say `depends`, so those 10 count for nobody. What each arm says there is listed, also without `unclear_it_dog`.
- Results are given by answer, by group and by scene. The six scenes repeat nine pairs, so they are not separate samples, and no error bars are given.
- No arm sees the extra fact that 9 pairs come with ("There are two dogs"). They stay in the count and are also listed apart.
- **Main comparison:** words + spaCy roles against words, as directions fixed and broken out of 244.
- **Mechanism check:** passes if words + spaCy roles gets at least 30 of the 36 swapped-role directions and at least 22 of the 24 voice directions.
- `inputs.json` pins the pairs, the rules, the models and the package versions. Scoring stops if any of them differs.
- One run. If a bug turns up later, both results are kept.

## What to expect

Written before the run. The word rule should get every swapped pair wrong, since swapping keeps the words. The role check should fix most of those, and break the verbs that work both ways ("met", "is married to"). It can't help with what Alice said, what "not" reaches, days or pronouns.

## Run it

```bash
pip install spacy==3.8.21 numpy==2.5.5 onnxruntime==1.32.0 tokenizers==0.23.3 torch==2.16.0 transformers==5.27.1
python3 -m spacy download en_core_web_sm   # 3.8.0
python3 test_arms.py                       # sentences and verbs that are not in the pairs
python3 score.py check MINILM MNLI         # inputs and denominators, no scores
python3 score.py run MINILM MNLI
```

`MINILM` is the folder from the [G2 test](../sentence_structure_test/README.md). `MNLI` holds `config.json` and `pytorch_model.bin` (`roberta-large-mnli-*`), and `vocab.json` and `merges.txt` (`roberta-large-*`), from `https://s3.amazonaws.com/models.huggingface.co/bert/`.
