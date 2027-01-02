# A softmax that picks a category's parent

Code for [the design](../../docs/proposals/PARENT_SOFTMAX_DESIGN.md): a parent's probability from its descendants, its children and
its distance in meaning. On public examples it showed
[no clear gain over the closest name](PUBLIC_RESULT.md), and
[neither direction nor content passed the screen](MEANING_RESULT.md). Direction also
[isn't shown to beat counts of descendants](LOOP_RESULT.md) at finding a wrong link in a loop.

| File | What it does |
|---|---|
| `softmax.py` | The model, its fit, leaving groups out, the limit for "suggest or ask", and intervals by group |
| `public_examples.py` | Which English parents Simple English Wikipedia keeps, from the two slices in this repository |
| `pins.py` | The hashes of everything that may be read, and the fixed places of the files |
| `feature_table.py` | The three features of those parents, once. It needs the full graph, its counts and the pinned encoder, and refuses others |
| `trial.py` | Checks the table against the examples, fits on one side and scores the other, once |
| `folders.py` | Which of John's folders it learns from and is tested on, and the totals. It reads no file |
| `filing.py` | Counts those folders, trains on the 100, and later freezes and scores the new ones once. Everything it writes is private |
| `direction_pairs.py`, `direction.py` | A layer on the fixed encoder that says whether one category lies above another ([plan](../../docs/proposals/PARENT_DIRECTION_AND_INTRO_PLAN.md)), and a cut for loops |
| `intros.py` | The first lines of each category's Wikipedia article. The text stays out of this repository |
| `summaries.py` | Has a model write a short text for the categories without a fitting article, from the name alone |
| `meaning_table.py`, `meaning_gate.py` | Direction, content and its origin as features for the 302 public examples to learn from, and a screen of whether they add anything. Each ran once ([result](MEANING_RESULT.md)) |
| `loops.py` | Public loops with one wrong link added by us, among names that the layer never learned from ([plan](../../docs/proposals/PARENT_LOOP_TEST_PLAN.md)). `loop_roster.jsonl` is the list |
| `loop_table.py`, `loop_gate.py` | The layer's score for each link, and whether it finds the wrong one more often than counts and closeness do. Each ran once ([result](LOOP_RESULT.md)) |
| `public_*.json*` | The tables, the layer, their receipts, the marks of the runs and the results |

```bash
python3 public_examples.py                                                    # totals only
python3 feature_table.py --graph category_parent.tsv --counts counts.u32      # done once, refuses a second run
python3 trial.py --table-sha256 HEX                                           # done once, refuses a second run
python3 meaning_table.py --help                                               # done once, refuses a second run
python3 meaning_gate.py --help                                                # done once, refuses a second run
python3 loop_table.py --help                                                  # done once, refuses a second run
python3 loop_gate.py --help                                                   # done once, refuses a second run
python3 filing.py --help                                                      # John's folders: on his PC, and each step after his yes
python3 -m pytest -q prototypes/parent_softmax                                # needs numpy and pytest
```

The public trial asks another question than John's filing does, so its result says nothing about his choices.
