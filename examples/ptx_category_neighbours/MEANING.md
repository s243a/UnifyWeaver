# Cuts and parents by meaning: the code

The rules, the test and its order are in
[CATEGORY_PARENT_MEANING_DESIGN.md](../../docs/proposals/CATEGORY_PARENT_MEANING_DESIGN.md).
This page only says what is built. **Nothing here has been judged or scored, and the
planned encoder has not been run.** It is opt-in: [DESCENDANTS.md](DESCENDANTS.md) and its
predicates are as they were, and so is the compiler.

| file | does |
|---|---|
| [`encode_titles.py`](encode_titles.py) | a vector for each category title |
| [`meaning.py`](meaning.py) | topics, entropy, direction, the links to cut and the cost of each parent |
| [`meaning_run.py`](meaning_run.py) | the steps that need no judge: `gate`, `changes`, `check` |

**Cuts.** The number stays the smallest possible. `Meaning.cut` chooses among the smallest
sets of `cycle_cuts.py`; without weights it returns the baseline's own.

**The pick.** `Meaning.costs` gives every link a whole number from 0 to 10,000. It goes where
the span was in `spans/4`, and `closest_span/3` and `near_span/4` run unchanged. The two
kernels have the same number of IR ops as with spans.

**The gate** decides on unrounded numbers and writes the weights it accepts to its file: counts
alone if topics didn't pass. `changes` reads them from there and never fits.

**Refusals.** Vectors are checked before use: hashes, titles, shape, finite numbers, the graphs
they were made for and, without `--exploratory`, the pinned encoder on the CPU, 64 topics and the
same clean commit. The weights are not given if a value isn't finite, if counts and topics can't be
told apart, if there are no links, if the fit doesn't settle, or if the count weight isn't above 0. A cut that leaves a
cycle, or a group whose smallest cuts were not all found, is an error.

## Running it

```bash
X=examples/ptx_category_neighbours
python3 $X/encode_titles.py --fake --out fake.npz      # made-up vectors, to try the code
python3 $X/meaning_run.py check fake.npz --exploratory # needs swipl, about a minute
python3 $X/meaning_run.py gate fake.npz --exploratory --out gate.json
python3 $X/meaning_run.py changes fake.npz --exploratory --gate gate.json
python3 -m unittest tests/test_ptx_category_meaning.py
```

`exploratory` is then true in the output, which only shows that the code runs. None is kept here.

The planned run, not yet made, leaves out `--fake` and `--exploratory`. It needs the pinned e5 in
the local Hugging Face cache, and uses the CPU only.

## Checked so far (CPU)

- `check` on both graphs, with made-up vectors and with all-MiniLM-L6-v2: every category in plain
  SWI-Prolog equals Python, 0 wrong, and so do the rows simulated on the GPU kernel.
- Every arm cuts 8 links on each graph and leaves no cycle.
- Tests: entropy at equal size against every possible draw; the cut against trying every set of
  links on small graphs; topics and cuts that don't depend on the order or the numbering; a file of
  vectors changed in each way it is checked for.
