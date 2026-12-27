# Cuts and parents by meaning: the code

The rules, the test and its order are in
[CATEGORY_PARENT_MEANING_DESIGN.md](../../docs/proposals/CATEGORY_PARENT_MEANING_DESIGN.md).
This page says what is built and what the one run showed. **No pick or cut has been judged,
so nothing here says that a parent got better.** It is opt-in: [DESCENDANTS.md](DESCENDANTS.md) and its
predicates are as they were, and so is the compiler.

| file | does |
|---|---|
| [`encode_titles.py`](encode_titles.py) | a vector for each category title |
| [`meaning.py`](meaning.py) | topics, entropy, direction, the links to cut and the cost of each parent |
| [`meaning_run.py`](meaning_run.py) | the steps that need no judge: `gate`, `changes`, `check` |
| [`full_graph_loops.py`](full_graph_loops.py) | step 5 of the design: how many cycles the full English graph has that could be tested. Links and titles only; not run yet |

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

## Result: topics did not pass the gate

One run with the pinned e5 on the CPU, at `1dd7a531a`, on 27 December 2026. Fitted on 22,785
Simple English links, scored on 15,508 English ones under 3,986 parents:

| which end is the parent, from .. | right | against counts, in points (95% interval) |
|---|---:|---:|
| descendant counts | 88.79% | |
| counts and topic entropy | 88.86% | +0.07 (-0.05 to +0.19) |
| the same, entropy at equal size | 88.87% | +0.08 (-0.10 to +0.24) |
| topic entropy alone | 81.73% | -7.06 (-8.00 to -6.24) |

Without any title that is also in Simple English (10,984 links) the gain is +0.02 (-0.11 to +0.16).

- **Entropy showed no gain in direction here.** It is strongly correlated with the counts
  (r = 0.80), and the interval includes 0. That isn't proof that the two say the same. The log
  loss was slightly worse with topics (0.2875 against 0.2829). By the rule set beforehand,
  topics leave the cost of a cut, and arm B goes on with distance and counts.
- **The gate looks only at links outside cycles.** Inside them the two can part: of the 6 cycles of
  just two categories, counts and entropy keep opposite links in 3 (`Sound` and `Acoustics`,
  `Kinematics` and `Mechanisms_(engineering)`, `New_media_art` and `Interactive_art`), the same one in 2,
  and neither decides 1. Which is right hasn't been judged. This was noticed after the run and
  changes no rule.
- **The code took out more than the design says.** For what lies below a category, `meaning.py`
  takes out the links inside *every* group, where the design's text takes out those inside the
  *own* group. The gate ran with the code as it was, and its result and weights stand for that
  code only. For the full graph the design's text is the rule, so these weights don't carry over.
- **What is left of meaning in the cuts is distance, and it changes little.** Against counts alone
  it moves the cut in 1 English and 2 Simple English groups, of the 12 that have a choice. (With
  topics out, `meaning` and `without topics` in the output are the same rule.)
- **The pick of a parent is a different question, and is still open.** There entropy has a fixed
  quarter of the cost, whatever the gate says. The table is about which end of a link is the parent,
  not about which of several parents is better.

How many picks differ from the parent with the fewest descendants. These only describe:

| ranked by .. | English, of 11,562 | Simple English, of 9,105 |
|---|---:|---:|
| distance, count and entropy | 1,473 | 1,602 |
| distance and count | 1,251 | 1,332 |
| distance alone | 2,569 | 2,443 |

The whole output is in [`results/meaning_gate.json`](results/meaning_gate.json) and
[`results/meaning_changes.jsonl`](results/meaning_changes.jsonl). The title vectors (28 MB,
SHA-256 `a648013224806a6ba1899850b770e4e948255758c07df3c3a96a21736707b98e`) are not kept in the repo.
The three commands took 1 minute 38 seconds and each ended with exit code 0. K = 32 and K = 128,
which the design lists for development, were not run and are left out: they can't rescue this gate.
The gate also ran before steps 1 and 2 of the design's order, which need a judge.

## Running it

```bash
X=examples/ptx_category_neighbours
python3 $X/encode_titles.py --fake --out fake.npz      # made-up vectors, to try the code
python3 $X/meaning_run.py check fake.npz --exploratory # needs swipl, about a minute
python3 $X/meaning_run.py gate fake.npz --exploratory --out gate.json
python3 $X/meaning_run.py changes fake.npz --exploratory --gate gate.json
python3 -m unittest tests/test_ptx_category_meaning.py
```

`exploratory` is then true in the output, which only shows that the code runs. No such output is kept here.

The planned run left out `--fake` and `--exploratory`. It needs the pinned e5 in the local
Hugging Face cache, and uses the CPU only.

## Checked so far (CPU)

- `check` on both graphs, with made-up vectors and with all-MiniLM-L6-v2: every category in plain
  SWI-Prolog equals Python, 0 wrong, and so do the rows simulated on the GPU kernel.
- Every arm cuts 8 links on each graph and leaves no cycle.
- Tests: entropy at equal size against every possible draw; the cut against trying every set of
  links on small graphs; topics and cuts that don't depend on the order or the numbering; a file of
  vectors changed in each way it is checked for.
