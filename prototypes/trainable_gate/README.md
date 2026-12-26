# A trainable gate that starts from a learned rule

John's idea: what was learned about attention and types can be the starting point of a trained gate. The question it answers is the one of `../fallback_rules/name_types.pl`: *he* points at *Winsor*, but the parser calls Winsor a place. Which one is right?

`gate_spec.pl` declares the gate in Prolog. The declarative model compiler (`src/unifyweaver/targets/declarative_model_torch.pl`) turns the same clauses into PyTorch, so nothing is written twice.

- **Two candidates:** believe the pronoun or believe the parser. The softmax over the two is the trust.
- **It starts as the learned rule:** `4.42 + 1.49 * logit(attention)`. Training learns only corrections to those numbers, and a small penalty pulls the corrections back to 0.
- **Two new inputs, starting at 0:** whether WordNet also knows the name as the parser's type (*Taiwan* is a place there, *Winsor* isn't), and whether the pronoun is *she*, which can be a ship.

```
export WNDB=...            # WordNet 3.0, the dict files
python train.py --test     # needs torch and swipl, about 10 seconds
python curve.py
python -m pytest test_gate.py
```

## Results (`run/result.txt`, `run/curve.txt`)

Trained on the 82 conflicts that the rule came from, tested on the 98 others:

| 98 test conflicts | Right | Log loss (lower is better) |
|---|---|---|
| The learned rule, before training | 91 | 0.184 |
| After training | 91 | 0.167 |

- **PyTorch and SWI-Prolog give identical scores**, before and after training.
- **Training changed no decision.** Its trust became slightly better, and both new inputs moved the expected way: -0.78 when WordNet backs the parser and -0.51 for *she*. That lowered the trust in the two wrong ships and in *Taiwan*, but not past one half. On the training conflicts, leaving one out each time, the count didn't improve either (72 of 82).
- **The start matters when examples are few:**

| Trained on | From the learned numbers | From zero |
|---|---|---|
| nothing | 91.0 | (no decision) |
| 5 | 83.6 | 81.7 |
| 10 | 87.8 | 85.7 |
| 20 | 89.5 | 87.8 |
| 40 | 91.8 | 91.5 |
| 82 | 91.0 | 92.0 |

Right answers of 98, averaged over 20 random draws. With 5 to 20 examples, training made the learned start worse, so that few should not be trained on with this penalty. With all 82, starting from zero gets as many right, but its trust is less accurate (log loss 0.239 against 0.167).

## Limits

- The learned start and the training use the same 82 conflicts, so the start is not independent of them. The 98 test conflicts had already been used once, to test the start.
- The labels are Claude's and the text is Wikipedia.
- The attention itself is still one fixed head. A gate over all 144 heads, starting at head 10-2, is the natural next thing to train, and it needs more labelled pronouns.
