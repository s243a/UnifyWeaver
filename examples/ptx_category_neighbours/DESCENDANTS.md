# The closest parent by everything below it

[README.md](README.md) calls the parent with the fewest *children* the closest.
`Vision` has 6 children, so it beats `Artificial_intelligence_engineering` with 7
as the parent of `Computer_vision`. But 1,442 categories lie somewhere below
`Vision`, and 601 below the other. Here the closest parent is the one with the
fewest *distinct descendants*. This is a baseline from the graph alone, with no
embeddings and no entropy, and the compiler was not changed.

```
$ python3 examples/ptx_category_neighbours/run.py show --by descendants Computer_vision Machine_learning
Computer_vision: closest shared parent Artificial_intelligence_engineering (7 children, 601 descendants)
    Machine_learning  (0.143)
    Neural_networks  (0.143)
    Cognitive_architecture  (0.143)
Machine_learning: closest shared parent Artificial_intelligence_engineering (7 children, 601 descendants)
    Neural_networks  (0.144)
    Multi-agent_systems  (0.144)
    Computer_vision  (0.143)
```

**In short:** where a category has more than one parent to pick from, the
descendant count picks another one about one time in five. How cycles are handled
hardly matters on these links: it changes at most 33 picks of 9,105. Whether the
new picks are *better* is not measured here; [a later blind test](PARENT_BALLOT_RESULT.md) couldn't tell.

## What is counted

A parent's **span** is the number of distinct categories below it. Links are
followed from parent to child. [`descendants.py`](descendants.py) finds the
strongly connected components (Tarjan), and goes through them children first,
giving each the union of its children's sets as a bitset. So:

- a category reached along two paths counts once;
- categories on one cycle count none of each other, and all have the same span;
- components serve the counting only. No category is merged: the children, the
  weights and the neighbours come from the links as they are.

A second count checks every span, sharing no step with the first: from each
category, one walk down and one walk up. What only the walk down finds is its span.

[`descendants.pl`](descendants.pl) then has a form of each control, with the span as
an ordinary integer column, `spans(X, P, Children, Span)`:

| control, unchanged | by span |
|---|---|
| `closest/3` | `closest_span/3`: fails if no parent is eligible |
| `near/4` | `near_span/4` |
| `near3/8` | `near3_span/8` |

Only the pick differs. A parent is eligible if it has 2 to `CAP` = 32 children in
the links as they are; the smallest span wins, and the first link wins a tie. The
children searched, `5040 // children` and the codes are as before. A row gets the
same code from both forms, so coverage is the same too, and a row with no eligible
parent gets the same answer.

The control is as it was: its program, facts and kernels on both graphs
have the hashes recorded in #4639's GPU run.

## What changes

`compare.py`, on both slices:

| `CAP` = 32 | English | Simple English |
|---|---:|---:|
| categories / links | 14,368 / 27,860 | 10,396 / 29,818 |
| with an eligible parent | 11,562 (80.5%) | 9,105 (87.6%) |
| no eligible parent: over the cap / only children / no parent | 1,875 / 583 / 348 | 421 / 520 / 350 |
| with several eligible parents | 5,482 | 5,513 |
| **pick another parent by span** | **1,205** | **1,090** |
| same winner, of those with several | 78.0% | 80.2% |
| two parents of one category in the same order, ties left out | 82.9% of 10,168 | 87.6% of 10,248 |
| .. tied in either order, so left out | 954 | 1,339 |
| any two eligible parents in the same order, ties left out | 80.6% of 5.4 million | 79.7% of 5.7 million |

These equal the numbers of dot's exploration at d554405b3 to the last row, `Vision` and
`Artificial_intelligence_engineering` included. There was no discrepancy to explain.

Some of the English picks that change (children, span):

| category | by children | by span |
|---|---|---|
| `Computer_vision` | `Vision` (6, 1,442) | `Artificial_intelligence_engineering` (7, 601) |
| `Determinacy` | `Set_theory` (11, 221) | `Game_theory` (21, 38) |
| `Hypertext_Transfer_Protocol` | `Hypertext` (6, 308) | `Web_development` (16, 34) |
| `Abstract_data_types` | `Abstraction` (3, 6,862) | `Type_theory` (4, 7) |
| `Awards_by_subject` | `Categories_by_topic` (5, 12,374) | `Awards` (5, 45) |
| `Process_safety` | `Process_engineering` (4, 2,411) | `Safety_engineering` (7, 13) |
| `Mechanics_journals` | `Mechanics` (19, 5,290) | `Physics_journals` (23, 30) |
| `Companies_by_continent` | `Companies` (2, 18) | `Economies_by_continent` (4, 13) |

They were chosen to show the kinds of change, the last one a doubtful one, and are
not a sample to judge by.

## Below is not always inside

A link says that a category is *filed under* another, not that it is a kind or a
part of it. Two steps can already leave the subject, so a span is about reach in the
graph and only sometimes about how broad a topic is:

- **Maintenance links.** `Container_categories` has 13,681 of the 14,368 English
  categories below it and `Categories_requiring_diffusion` 12,859, because they gather
  categories that need upkeep, whatever the subject. Both are over the cap here, so
  they are never picked, but a smaller one could be. In Simple English,
  `Hidden_categories`, `Container_categories` and
  `CatAutoTOC_generates_Large_category_TOC` form a cycle.
- **Long chains.** `Physics` reaches 7,147 English categories, half the slice. 19 of
  the 3,678 eligible English parents and 50 of the 3,840 Simple English ones reach
  more than half.
- **Cycles.** `Humans`, `Society` and `Humanities` are on one, so each has the span
  10,701. The children, 4, 16 and 7, still tell them apart for the control.
- **The slice.** Spans count what is in these files, not all of Wikipedia.

Whether a pick by span gives better neighbours needs a judgment of meaning. That
is a separate evaluation, and no number on this page is one.

## Another way with cycles: take links out

The counts above tie the categories of a cycle. The other usual way is to remove links until no
cycle is left. [`cycle_cuts.py`](cycle_cuts.py) removes as few as possible (a minimum feedback arc
set), every link counting the same, each component apart, and never a link between
two components. Nothing above depends on it.

| | English | Simple English |
|---|---:|---:|
| components with a cycle, by size | 2, 2, 2, 2, 2, 3, 5, 5 | 2, 3, 4, 6, 35 |
| categories on a cycle / eligible parents among them | 23 / 20 | 50 / 41 |
| links removed, the fewest possible | 8 | 8 |
| links removed by depth-first search | 8 | 15 |
| picks that differ from the tied spans: fewest / depth-first | 12 / 11 | 18 / 33 |
| parents of one category in the opposite order: fewest / depth-first | 27 / 26 of about 10,800 | 6 / 27 of about 11,100 |

- **They are the fewest.** The search is exact and finished on every component, in 35
  steps at most, with no gap and nothing timed out. It is limited in steps, not
  seconds, so it repeats. There is a proof apart from it too: each component has as
  many cycles with no link in common as links removed. A check of its own (Kahn's)
  finds no cycle left in either version.
- **Which ones is a convention.** Most components have several sets as small, up to
  10; the one that comes first in the file is used. Trying the
  others, a component at a time, moves up to 6 English and 14 Simple English picks,
  against the 12 and 18 for cutting instead of tying. Between `Sound` and
  `Acoustics`, which lead to each other, the graph alone can't say which link is wrong.
- **Depth-first is not the fewest** in general: 15 links against 8 on Simple English.

The links removed are in [`results/compare.jsonl`](results/compare.jsonl).

## Checks and cost

Every predicate on every category of both graphs, as they are and under shuffled
IDs, gives in plain SWI-Prolog what the Python reference gives: 0 wrong, the control's
and the new ones. On the rows picked for their edges the compiler's oracle and the simulator agree
too. The tests add small graphs with cycles, self-loops, ties, only children, parents
over the cap and no links, where every row's raw kernel columns and status are pinned,
and compare the cuts with trying every set of links.

| | IR ops, English | Simple English | SWI ms per 1,000 rows, English |
|---|---:|---:|---:|
| `closest/3` / `closest_span/3` | 349 / 611 | 1,015 / 1,475 | 2.9 / 5.8 |
| `near/4` / `near_span/4` | 891 / 1,152 | 1,647 / 2,430 | 6.2 / 6.5 |
| `near3/8` / `near3_span/8` | 15,689 / 15,848 | both refused | 22 / 24 |

Read the first line with care: `closest/3` takes any parent, `closest_span/3` only
one with 2 to `CAP` children. They answer different questions, so their sizes and
times don't compare two ways to one answer. The `near` forms do the same work under
a parent picked another way.

`near3_span/8` is refused on Simple English for the reason `near3/8` is: one
category with 27 parents. On English it is close to the same limit. With the children
beside the span in one list it was one item over the 8,192, so the list holds the
parent and its span only.

Preparing the counts, in plain Python on one core of a cloud machine (medians of 7):

| | English | Simple English |
|---|---:|---:|
| spans: time / peak memory allocated | 59 ms / 30 MB | 46 ms / 20 MB |
| the checking walks | 440 ms / 3 MB | 582 ms / 2 MB |
| the fewest links | 23 ms / 3 MB | 43 ms / 2 MB |

The whole process peaks at 68 MB and 56 MB, the links and Python included.

**On the GPU** (GTX 1660 SUPER, driver 591.74, commit f8266fbe9, Dec 27 2026), no
row was wrong in any of the 10 kernels, in what the op returned or in the kernel's own
buffers. Only the two `near3` forms on Simple English were refused, as expected.
Median kernel time in ms, end to end in brackets:

| links | predicate | JIT level | 1,024 rows | 16,384 | 262,144 |
|---|---|---|---:|---:|---:|
| English | `closest/3` | default | 0.06 (1.1) | 0.07 (1.2) | 0.28 (2.4) |
| | `closest_span/3` | default | 0.07 (1.0) | 0.13 (1.2) | 2.12 (4.6) |
| | `near/4` | default | 0.07 (1.4) | 0.17 (1.2) | 2.71 (5.6) |
| | `near_span/4` | default | 0.08 (1.2) | 0.15 (1.1) | 1.13 (4.0) |
| | `near3/8` | 1 | 0.56 (1.6) | 1.59 (3.3) | 26.4 (32.2) |
| | `near3_span/8` | 1 | 0.57 (1.7) | 1.81 (3.1) | 26.9 (32.1) |
| Simple English | `closest/3` | default | 0.08 (1.1) | 0.19 (1.1) | 1.76 (4.5) |
| | `closest_span/3` | default | 0.10 (1.0) | 0.24 (1.2) | 3.08 (6.1) |
| | `near/4` | default | 0.11 (1.2) | 0.25 (1.4) | 2.57 (5.6) |
| | `near_span/4` | 1 | 0.15 (1.2) | 0.40 (1.5) | 4.86 (8.2) |

Picking by span costs `near3` next to nothing. For `near/4` the largest batch goes both
ways: the span form takes less than half the time on English, though it has more
ops, and nearly twice the time on Simple English, where its size also puts it at another
compile setting. The cause was not looked into, and it is one run on one PC, so this says
nothing general about speed.

## The data

| | SHA-256 of `category_parent.tsv` | of the spans, as a JSON list by ID |
|---|---|---|
| `wide_enwiki` | `9be8d6b1fd6ccbee8c05f688d567bfc14b21b1db5d8d119189301fd9bdf1e526` | `27bfa47571e5f71a92f62fd32e3e7b13d57596290bb47c1e8ac69c599f063a47` |
| `wide_simplewiki` | `30cf1b04cf8a98d9f30f04be17abf44aa1049a84c37f267ef9af53c479be6e6a` | `e6b1c70d51ff32eb41ba5ff0688107441837115d4a441f4dc0b2c118f0f09690` |

## Running it

```bash
E=examples/ptx_category_neighbours; O=~/.cache/ptx_category_neighbours; mkdir -p $O
python3 $E/compare.py --out $O/compare.jsonl                     # CPU, no Prolog, under a minute
python3 $E/compare.py report $O/compare.jsonl
python3 $E/run.py check --by descendants --data wide_enwiki,wide_simplewiki --variants real,shuffled \
  --out $O/check_descendants.jsonl                               # CPU, needs swipl, a few minutes
python3 $E/run.py gpu --by descendants --data wide_enwiki,wide_simplewiki --variants real \
  --out $O/gpu_descendants.jsonl                                 # needs CUDA, about 5 minutes
```

`gpu` runs each control beside its new form, with the checks and timings
README.md describes. The records behind this page are
[`results/compare.jsonl`](results/compare.jsonl),
[`results/check_descendants.jsonl`](results/check_descendants.jsonl) (both CPU, in the
cloud) and [`results/gpu_descendants.jsonl`](results/gpu_descendants.jsonl). Tests:
`tests/test_ptx_category_descendants.py`.
