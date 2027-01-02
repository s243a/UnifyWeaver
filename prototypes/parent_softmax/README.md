# A softmax that picks a category's parent

Code for [the design](../../docs/proposals/PARENT_SOFTMAX_DESIGN.md): a parent's probability from its descendants, its children and
its distance in meaning. So far it has only run on made-up data.

| File | What it does |
|---|---|
| `softmax.py` | The model, its fit, leaving groups out, the limit for "suggest or ask", and intervals by group |
| `public_examples.py` | Which English parents Simple English Wikipedia keeps, from the two slices in this repository |
| `feature_table.py` | The three features of those parents. It needs the full graph, its counts and the pinned encoder |
| `trial.py` | Fits on one side of the public examples and scores the other |

```bash
python3 public_examples.py                                                    # totals only
python3 feature_table.py --graph category_parent.tsv --counts counts.u32 --out table.jsonl
python3 trial.py table.jsonl result.json
python3 -m pytest -q prototypes/parent_softmax                                # needs numpy and pytest
```

The public trial asks another question than John's filing does, so its result says nothing about his choices.
