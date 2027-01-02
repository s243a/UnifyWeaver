# A softmax that picks a category's parent

Code for [the design](../../docs/proposals/PARENT_SOFTMAX_DESIGN.md): a parent's probability from its descendants, its children and
its distance in meaning. On public examples it showed
[no clear gain over the closest name](PUBLIC_RESULT.md). It hasn't seen John's folders.

| File | What it does |
|---|---|
| `softmax.py` | The model, its fit, leaving groups out, the limit for "suggest or ask", and intervals by group |
| `public_examples.py` | Which English parents Simple English Wikipedia keeps, from the two slices in this repository |
| `pins.py` | The hashes of everything that may be read, and the fixed places of the files |
| `feature_table.py` | The three features of those parents, once. It needs the full graph, its counts and the pinned encoder, and refuses others |
| `trial.py` | Checks the table against the examples, fits on one side and scores the other, once |
| `folders.py` | Which of John's folders it learns from and is tested on, and the totals. It reads no file |
| `filing.py` | Counts those folders, trains on the 100, and later freezes and scores the new ones once. Everything it writes is private |
| `content.py` | One more feature: how close a category is to the other things a parent holds ([plan](../../docs/proposals/PARENT_CONTENT_FEATURE_PLAN.md)) |
| `content_table.py`, `content_gate.py` | That feature for the 302 public examples to learn from, and a screen of whether it adds anything. Not run yet |
| `public_*.json*` | The table, its receipt, the mark of the one run and its result |

```bash
python3 public_examples.py                                                    # totals only
python3 feature_table.py --graph category_parent.tsv --counts counts.u32      # done once, refuses a second run
python3 trial.py --table-sha256 HEX                                           # done once, refuses a second run
python3 filing.py --help                                                      # John's folders: on his PC, and each step after his yes
python3 -m pytest -q prototypes/parent_softmax                                # needs numpy and pytest
```

The public trial asks another question than John's filing does, so its result says nothing about his choices.
