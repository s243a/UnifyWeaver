# Parent rules against John's filing of Wikipedia categories

Code for [the plan](../../docs/proposals/PEARLTREES_PARENT_TEST_PLAN.md). John has folders that stand for Wikipedia
categories. Of the parents that Wikipedia gives a category, does the one with the fewest descendants, the fewest children
or the closest name match the main parent he chose?

It was scored once, and no rule came out as clearly better: [`RESULT.md`](RESULT.md). The rule that the code and
`result.json` call `closest/3` is really `closest_span/3`. The label stays as it was when it was scored. The tests and rehearsals use made-up data.

| File | What it does |
|---|---|
| `category_pool.py` | Reads the exports and the category graph, finds the folders that stand for a category, and lists each one's candidates |
| `parent_rules.py` | The rules and the pinned encoder. They see candidates in order of their names, with no sign of which is the main parent |
| `grading.py` | The totals that are published, the fixed wording rule, and the private breakdowns |
| `run.py` | The three steps below |
| `made_up_export.py` | Two made-up accounts and a made-up category graph |
| `expected_structure.json` | The totals that the plan states. The real data has to match them |
| `RESULT.md`, `result.json` | The one score, and its totals as the run wrote them |
| `FREEZE.md` | Two locks set aside without a score, and why |

## The steps

```bash
INPUTS="--groups NEWER.rdf --old OLD.rdf --graph category_parent.tsv --counts counts.u32 --inside ID"
python3 run.py structure $INPUTS
python3 run.py freeze $INPUTS --private NEWDIR --manifest manifest.json
python3 run.py score --private DIR --manifest manifest.json --manifest-sha256 HEX --out result.json
```

1. **structure** stops if a total that the plan states differs. Then it prints all totals, which are to be kept private. It
   scores nothing and loads no encoder.
2. **freeze** does the same check and then writes the candidates, the answers and the totals to files in a new private folder.
   It prints only the size of each set and the manifest's hash. The manifest gets the hashes of them all, of everything that was read, of the plan, the code and every encoder file, and a random
   mark, so that no other freeze can stand in for this one. It encodes nothing.
3. **score** needs the hash of the manifest that was approved, and stops if anything changed since. It saves every pick
   before it opens the answers. From then on a second try is refused, even after a crash.

The private folder has to be new, outside any git checkout, and closed to other users. On a Windows drive that can't be
checked, so it has to be on the Linux side of WSL. No step replaces a file that exists. Keep the manifest private too, and
publish only its hash.

`result.json` holds the totals of the main view. Each comparison also says whether its lead holds without the three largest
branches, and whether the second view points the same way. The totals of the second view and the old account, and everything by
branch, year or number of candidates, go to `details.json` in the private folder, for John.

The encoder is `intfloat/e5-small-v2` at a pinned revision, read from the local copy and run on the processor, one name at a
time. Made-up data needs `--made-up` and `--expect`, and uses an encoder that counts hashed words. The flag and the made-up
account have to go together, so neither kind of run can pass for the other.

## Rehearsal and tests

```bash
python3 made_up_export.py NEWDIR        # writes groups, old, graph, counts and an empty expect.json
python3 -m pytest -q prototypes/pearltrees_parent_rules
```

The tests need only pytest and take a few seconds.
