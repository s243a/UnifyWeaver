# Nearest neighbours of Wikipedia categories, with lists of pairs on the GPU

The first use of the row compiler's lists on real links. Which Wikipedia
categories are closest to a given one? [`neighbours.pl`](neighbours.pl) says it
in plain Prolog, and each predicate becomes one GPU row kernel, a row per
category ([PTX_PREDICATE_BODIES.md](../../docs/proposals/PTX_PREDICATE_BODIES.md)
§10.8 to §10.10). Nothing in the compiler was changed for it.

```
$ python3 examples/ptx_category_neighbours/run.py show Machine_learning Superfluidity Physics
Machine_learning: closest shared parent Artificial_intelligence_engineering (7 children)
    Neural_networks  (0.144)
    Multi-agent_systems  (0.144)
    Computer_vision  (0.143)
Superfluidity: closest shared parent Exotic_matter (2 children)
    Dark_matter  (0.500)
Physics: closest shared parent Categories_requiring_diffusion (624 children), over the cap: not searched
```

**Status:** every answer agrees on the CPU. The GPU run has not been done, so
there are no GPU timings here yet.

## The question

A parent category with few children says more about them than one with many. So
the *closest* parent is the one with the fewest children, and two categories
are *related* by `V = 5040 // children`, summed over the parents they share.
That is the resource allocation index, `1 / children`, rounded down to whole units
of 1/5040; the row kernels have whole numbers only.

| predicate | answer | with a list | the same answer another way |
|---|---|---|---|
| `closest/3` | the closest parent | pairs, `foldl/4` | `closest_agg/3`: aggregates over a key made for them |
| `related/3` | how related two categories are | two lists, `member/2` in both | `related_facts/3`: both scans in the aggregate |
| `near/4` | another child of the closest shared parent | pick the parent from a list, look its children up | `near_join/4`: one list over parents and children |
| `near3/8` | the three most related children of that parent | pick, look up, score as pairs, fold into a top three | |

A shared parent is one with another child in it. Its children are searched
only if it has at most `CAP` of them (32 here), and the row says so: code 1 is
found, 0 is that no neighbour exists, 2 is that the closest shared parent is
over the cap and was not searched. `near/4` and `near_join/4` also give that
parent's size; `near3/8` gives only the code, and `closest/3` or `near/4` the size.

`near3/8` is an approximation. It looks under one parent, not under all.

## The data

Public category links that were already in the repo, `data/benchmark/wide_enwiki`
and `wide_simplewiki`: child and parent, cut from the Wikipedia category dumps
(the English one is described in `prototypes/mu_cosine/REPORT_widen_enwiki.md`).
Sizes are within the slice, not of the whole of Wikipedia.

| | English | Simple English |
|---|---:|---:|
| categories / links | 14,368 / 27,860 | 10,396 / 29,818 |
| most parents of a category / most children | 9 / 1,130 | 27 / 1,825 |
| found | 11,562 (80.5%) | 9,105 (87.6%) |
| closest shared parent over the cap | 1,875 (13.0%) | 421 (4.0%) |
| an only child of every parent | 583 (4.1%) | 520 (5.0%) |
| no parent | 348 (2.4%) | 350 (3.4%) |
| `near3/8`'s first is a true nearest: of those found / of all with a neighbour | 98.5% / 84.8% | 96.9% / 92.6% |
| `near3/8`'s picks in a true top three: of those found / of all | 84.8% / 72.5% | 77.7% / 74.1% |

"True" is a search of every parent's children with exact `1 / children`; a pick
that ties with the third best counts. Of the 1,875 English categories over the
cap, 370 have a maintenance category as their closest shared parent
(`Container_categories`, `Categories_requiring_diffusion`); the others sit in long
lists such as `Engineers_by_nationality`.

Two more versions of the same links test the made-up tables used so far
(`benchmarks/ptx_findall_trace`). *Shuffled* is the same graph, and is asked the
same rows, under random IDs: only where things lie in the tables differs. *Even*
has as many categories, parents, children and links but spreads them evenly,
then moves some to make one category of 9 parents and one parent of 32
children, so that its kernels are as wide. It is another graph with its own
answers.

## What it shows so far (CPU)

**The answers are right.** Every predicate on every category, 14,368 English
and 10,396 Simple English ones, gives in plain SWI-Prolog what a separate Python
reference gives; so do the shuffled and even versions. Rows picked for their
edges (most parents, no parent, an only child, ties, closest shared parents of
`CAP - 1`, `CAP` and `CAP + 1` children, unknown IDs) agree on the oracle and on
the simulator of the GPU kernel; `closest/3` was simulated on every English
category as well. Every kernel assembles for the GTX 1660
SUPER (`ptxas`, sm_75).

**Lists make the kernels smaller, and more so the harder the question.**

| English, IR ops | with lists | without, or as one join | |
|---|---:|---:|---:|
| closest parent | 349 | 550 | 1.6 times |
| related | 487 | 1,426 | 2.9 times |
| one neighbour | 891 | 12,179 | 14 times |
| three neighbours | 15,689 | | |

A row kernel has a slot for every answer the tables could give. The join needs
9 parents times 32 children, 288 slots. In steps it is 9, then 32, because the
parent picked from the list keeps its ID status and can be the next key. The
join takes `ptxas` 35 s, the steps 0.2 s.

**One category sets the width for all.** In Simple English,
`September_11_attacks` has 27 parents and no other category has over 13. Every
kernel is 27 wide for it: `related/3` is 3,367 ops, and 903 without that
category's links. `near3/8` is refused there.

**SWI-Prolog is quick at this size.** It answers `near3/8` for all 14,368
categories in 0.3 to 0.4 s on one CPU core, less than the GPU kernel takes to compile
(12 s in `ptxas`). The GPU can only pay for many more rows, or for the same
kernel used again and again. Up to 1,130 children, the slots nobody uses are
most of a kernel; Prolog only visits the links that are there.

## What was refused or awkward

[`limits.py`](limits.py) tries each of these again and prints what the compiler
says today.

| wanted | on main | instead |
|---|---|---|
| `5040 // W` in a row | no integer division | a column for it |
| is `P` a parent of `Y`: `broader(Y, P, _, _)` | a key of two IDs is a table of N·N cells, over 2^24 above 4,096 IDs | scan `Y`'s parents and compare |
| `( A ; B )` in a condition | no disjunction | not needed in the end: one parent has no child twice |
| the sorted top three as one clause per case | refused, rightly: that one case holds at a time needs the scores to be in order, which the compiler can't know | one if-then-else |
| score a candidate in a helper that gets the list | a list stays in its clause | everything in one clause |
| candidates from every parent, not only the closest | 72,883 slots, over the limit of 8,192 | the closest shared parent only |
| `near3/8` on Simple English | 71,049 slots, over the limit | not run |

`near3/8` on the English links goes over 8,175 slots, just under the limit of
8,192: a single category with ten parents and it would be refused too. A table
whose width is its widest key is the main thing real links ask more of than
the made-up ones did.

An empty table is worth a note too: with no links at all the kernels compile
and are right, but the oracle needs the tables declared `dynamic/1`, as
`categories.py` does.

## Running it

From the repo root. `check` needs `swipl`; `gpu` needs PyTorch with CUDA and
`cuda-python`, as `examples/ptx_rows/gpu_check.py` does.

```bash
R=examples/ptx_category_neighbours/run.py; O=~/.cache/ptx_category_neighbours; mkdir -p $O
python3 $R check --out $O/check.jsonl                    # CPU, about 3 minutes
python3 $R check --data wide_simplewiki --variants real --out $O/check.jsonl
python3 $R gpu --out $O/gpu.jsonl                        # real, shuffled, even
python3 $R gpu --data wide_simplewiki --variants real --preds closest/3,closest_agg/3,related/3,near/4 \
  --out $O/gpu.jsonl
python3 $R report $O/check.jsonl $O/gpu.jsonl
```

`gpu` stops without a CUDA device (`--dry-run` uses the simulator instead). It
starts a fresh process for each pair of predicates, which first checks every
category (for `related/3`, a pair for each) twice: what the op returns, and the
kernel's own buffers from a direct launch into junk-filled memory, before the op
casts or masks them. Both must equal the reference, and on the picked rows all
four buffers must equal the simulator's. A wrong row, a missing one or a bad
exit fails the run, and nothing is timed after a wrong row. Then it times three
things, the two predicates of a pair in turn:

- *kernel:* the launch alone, on prepared inputs;
- *op:* `RowPredicateOp` on rows already on the GPU, so also its input checks,
  its allocations and putting the result together;
- *end to end:* from rows on the host to results on the host.

Table upload and compile times are recorded apart, and so are the commit and
hashes of the program, facts, rows and exports. A process over `--wall-cap-s`
(900 s) is recorded as such.

The CPU records behind this page are in [`results/check.jsonl`](results/check.jsonl).
Tests: `tests/test_ptx_category_neighbours.py`.
