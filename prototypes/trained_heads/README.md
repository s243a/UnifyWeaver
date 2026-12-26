# A trained mix of BERT's attention heads, for what a pronoun means

`../fallback_rules` found that one head of BERT base, 10-2, points from a pronoun to the right noun. John asked to train the choice of head. All 144 get a weight:

`score(noun) = sum over heads of weight[head] * log(attention from the pronoun to the noun + 0.001)`

It starts as head 10-2 alone. The softmax over the nouns is the trust in each one.

```bash
export BERT_DIR=... WNDB=...                    # see ../attention_links and ../fallback_rules
python features.py RELEVER_DIR features.json    # attention of all heads, about a minute
python train.py features.json                   # a few seconds
python whole.py                                 # BERT, the heads and the parser's table as one model
python -m pytest test_heads.py                  # needs torch only
```

## Result (`run/result.txt`)

201 new pronouns from Wikipedia (`pronouns.json`) were labelled by Claude before any head was scored on them. Half joined the 99 earlier ones for training, and 100 were kept for one test. The pull towards the start was chosen on the training half.

| | Trained on: 200, scored in 8 folds | Test: 100 |
|---|---|---|
| Head 10-2 alone | 176 right, log loss 0.359 | 93 right, log loss 0.293 |
| Trained mix | 184 right, log loss 0.227 | 94 right, log loss 0.173 |

- **Head 10-2 was already good:** 93 of 100, on pronouns nobody had looked at.
- **Training barely changed the choices.** One more right out of 100 is no evidence of a gain.
- **It made the trust more accurate.** At a trust of 0.5 or more the mix was right 83 of 86 times, and below that 11 of 14.
- **The weights stay near the start:** 10-2 at 1.01, then 7-1, 4-11 and 5-4 at about 0.2.
- Adding the parser's facts (type fits, subject, sentence distance) didn't improve the folds either: 184 right, log loss 0.228. That run isn't kept here.

One of the six misses is arguable: *LLC* for *Warner Media, LLC* was marked wrong.

## One model (`model.py`, `whole.py`)

`PronounLinks` holds BERT and the head weights in one PyTorch module. The parser's answer goes in as a table that says which word pieces belong to which noun. The gradient of the loss reaches the head weights and the first layer of BERT, so training could change all 108.9 million numbers. Only the 144 head weights have been trained.

The parser itself isn't in PyTorch. It is spaCy's here, and its tables could come from the grammar on the GPU later (step G3).

## Limits

- The labels are Claude's and nobody else has checked them.
- The model must pick a noun, even when the right one was never named. Attention over nouns alone hides that case, as `../fallback_rules` found, so the trust here isn't the trust of the type gate.
