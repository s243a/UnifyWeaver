# A softmax that picks a category's parent

Code for [the design](../../docs/proposals/PARENT_SOFTMAX_DESIGN.md): a parent's probability from its descendants, its children and
its distance in meaning. So far it has only run on made-up data.

| File | What it does |
|---|---|
| `softmax.py` | The model, its fit, leaving groups out, the limit for "suggest or ask", and intervals by group |
| `public_examples.py` | Which English parents Simple English Wikipedia keeps, from the two slices in this repository |
| `pins.py` | The hashes of everything that may be read, and the fixed places of the files |
| `feature_table.py` | The three features of those parents, once. It needs the full graph, its counts and the pinned encoder, and refuses others |
| `trial.py` | Checks the table against the examples, fits on one side and scores the other, once |

```bash
python3 public_examples.py                                                    # totals only
python3 feature_table.py --graph category_parent.tsv --counts counts.u32      # writes public_table.jsonl and its receipt
python3 trial.py --table-sha256 HEX                                           # the hash that was approved
python3 -m pytest -q prototypes/parent_softmax                                # needs numpy and pytest
```

The public trial asks another question than John's filing does, so its result says nothing about his choices.
