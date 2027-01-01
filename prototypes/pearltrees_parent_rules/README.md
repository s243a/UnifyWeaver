# Parent rules against John's Pearltrees filing

Code for [the plan](../../docs/proposals/PEARLTREES_PARENT_TEST_PLAN.md). When a folder is linked to several possible
parents, does the smallest one or the one closest in meaning match the main parent John chose?

Nothing here has been run on his folders yet. The tests and rehearsals use made-up exports.

| File | What it does |
|---|---|
| `filing_pool.py` | Reads the export, gathers each folder's candidates, drops a folder whole when they can't be compared, and measures them |
| `parent_rules.py` | The rules and the pinned encoder. They see candidates in order of their number, with no sign of which is the main parent |
| `grading.py` | The totals that are published, the fixed wording rule, and the private breakdowns |
| `run.py` | The three steps below |
| `made_up_export.py` | Invented exports for the tests |
| `expected_structure.json` | The totals in the plan. The real export has to match them |

## The steps

```bash
python3 run.py structure EXPORT
python3 run.py freeze EXPORT --private NEWDIR --manifest manifest.json
python3 run.py score --private DIR --manifest manifest.json --manifest-sha256 HEX --out result.json
```

1. **structure** prints totals and stops if any differs from the plan. It scores nothing and loads no encoder. It also
   prints a hash of the candidate sets, to be kept private, which shows whether the folders are still the same ones if a
   total in the plan has to be corrected.
2. **freeze** writes the candidates and the answers to two files in a new private folder. The manifest gets the hashes
   of both, of the export as it was read, the expected totals, the plan, the code and every encoder file, and a random
   mark, so that no other freeze can stand in for this one. It encodes nothing.
3. **score** needs the hash of the manifest that was approved, and stops if anything changed since. It saves every pick
   before it opens the answers. From then on a second try is refused, even after a crash.

The private folder has to be new, outside any git checkout, and closed to other users. On a Windows drive that can't be
checked, so it has to be on the Linux side of WSL. No step replaces a file that exists.

## What is published

The manifest and `result.json` hold hashes and totals for the whole set, and a yes or no on whether each lead holds without
the three largest branches. Everything by branch, year or kind of link goes to `details.json` in the private folder, since
counts of a few folders could be worked out from several tables together. That file is for John.

On John's folders, dot reviews the structure check and the freeze first. Scoring then waits for John's yes.

The encoder is `intfloat/e5-small-v2` at a pinned revision, read from the local copy and run on the processor, one title at
a time. Made-up exports need `--made-up` and `--expect`, and use an encoder that counts hashed words. The flag and the
made-up account have to go together, so neither kind of run can pass for the other.

## Tests

```bash
python3 -m pytest -q prototypes/pearltrees_parent_rules
```

They need only pytest and take a few seconds.
