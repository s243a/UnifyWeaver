# Watching the grammar's rule gates learn

A small demonstration of the [rule gates](../../src/unifyweaver/grammar/README.md#how-far-to-trust-a-rule-gates). Each rule of the grammar has a number from 0 to 1 that says how far to trust it, and training moves it.

**The judge is made up.** It is a few lines of `demo.py`, so the right answers are known. This shows what each part of a gate can pick up. It says nothing about real text.

```bash
python3 examples/grammar_rule_gates/demo.py --plot     # under a minute on a CPU; --plot needs matplotlib
```

![Two bar charts: trust for unseen nouns with and without logical types, and trust that two unseen rules inherit](demo.png)

## 1. Logical types carry over to new nouns

The judge says that only something alive can chase or see. The gates learn that from 40 sentences about a cat, a dog, a store, a saw and wood. Then they are asked about 40 sentences with a sheep, a giant, an axe, a light and milk.

| Sentence | Trust |
|---|---:|
| *the giant chased the axe* | 0.98 |
| *the axe chased the giant* | 0.02 |
| *the milk was seen by the sheep* | 0.98 |
| *the sheep was seen by the milk* | 0.02 |

All 40 come out right. Without types, every sentence gets the same 0.40, because the rules are the same in all of them. The new nouns were never in training, but their types (set by hand in `logical_type/2`) were.

## 2. Inheritance reaches rules that were never seen

The judge trusts sentences about acting on something 9 times in 10, and about travel 1 time in 10. Training has no passive and no *went ... to buy ...*. Passives imply `acts_on` and purposes imply `travel`.

| Implication | Passive | *went ... to buy ...* |
|---|---:|---:|
| None | 0.50 | 0.50 |
| Soft, degree 0.5 | 0.64 | 0.41 |
| Hard | 0.70 | 0.37 |

Both move towards their parent, a hard implication further than a soft one. They don't get all the way to 0.91 and 0.10, where the trained rules are. A rule inherits what its parent group learned, and not what the other rules learned for themselves. How that splits depends on the penalty.

Degrees are fixed here. Training couldn't set them, since nothing in training uses an implied group.

## 3. Which rules go together, and can words foresee it?

This is the basis of singular vectors. From 245 sentences, the first three directions hold 22%, 21% and 17% of the variation. The first sets sentences about acting on something against sentences about travel (+0.70 against -0.68).

A linear map from the words of a sentence then foresees its place along them, on 246 other sentences: 61%, 97% and 92% of the differences explained. The word counts stand in for a language model's embedding, which would be the real thing. Here the words nearly give the rules away, so this is easy. It shows that the link is connected, not that it helps the gates.

## What it leaves out

- Every training sentence has one reading, and its weight is fitted as the chance that the reading is right. That treats the uses of rules as independent, which is fine for a demonstration only.
- Real use needs judged sentences, with "none of these" as an answer.

All numbers: [`results.json`](results.json). `tests/test_grammar_gates_demo.py` checks that what this page says still happens.
