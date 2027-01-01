# Parent rules against John's Pearltrees filing

Code for [the plan](../../docs/proposals/PEARLTREES_PARENT_TEST_PLAN.md). When a folder is linked to several possible
parents, does the smallest one or the one closest in meaning match the main parent John chose?

Nothing here has been run on his folders yet. The tests and rehearsals use made-up exports.

| File | What it does |
|---|---|
| `filing_pool.py` | Reads the export, gathers each folder's candidates, drops a folder whole when they can't be compared, and measures them |
| `parent_rules.py` | The rules and the pinned encoder. They see candidates in order of their number, with no sign of which is the main parent |
| `grading.py` | Totals, the fixed wording rule, and what is withheld for small groups |
| `run.py` | The three steps below |
| `made_up_export.py` | Invented exports for the tests |
| `expected_structure.json` | The totals in the plan. The real export has to match them |

## The steps

```bash
python3 run.py structure EXPORT
python3 run.py freeze EXPORT --private DIR --manifest manifest.json
python3 run.py score --private DIR --manifest manifest.json --out result.json
```

1. **structure** prints totals and stops if any differs from the plan. It scores nothing and loads no encoder.
2. **freeze** writes the candidates and the answers to two files in `DIR`, and their hashes, the code's and the
   encoder's to the manifest. It encodes nothing.
3. **score** stops if anything changed since the freeze. It writes every pick to `DIR` before it opens the answers,
   and it runs once: a second try is refused, even after a crash.

`DIR` can't be inside a git checkout. The manifest and the result hold totals and hashes only, with no folder's name,
number or link. On John's folders, `freeze` and `score` each wait for dot's check, and `score` for John's yes.

The encoder is `intfloat/e5-small-v2` at a pinned revision, read from the local copy and run on the processor, one
title at a time. `--encoder fake` counts hashed words instead. It is for made-up exports and is named in the output.

## Tests

```bash
python3 -m pytest -q prototypes/pearltrees_parent_rules
```

They need only pytest and take a few seconds.
