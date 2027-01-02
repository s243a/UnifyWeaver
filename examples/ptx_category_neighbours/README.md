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

**In short:** every answer is right, on the CPU and on a GTX 1660 SUPER. Lists
make the kernels smaller, and about three to five times faster in the kernel
launches than the same question without one. Picking the parent from a list first,
and only then looking up its children, is about fourteen times faster in the
launches than one list over the join. Those are launches of 262,144 rows on
prepared inputs; from host to host the gains are about 1.4 to 1.6 times, and 8.
Once a kernel is ready, the GPU answers a big batch an estimated hundred times
faster or more than SWI-Prolog would by working each row out again, but preparing
the kernel costs about as much as a million rows in Prolog.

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

[DESCENDANTS.md](DESCENDANTS.md) tries another meaning of "closest", the parent
with the fewest categories anywhere below it. It is opt-in and changes nothing here.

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

## What it shows

**The answers are right.** On the GPU no row was wrong in any of 25 runs. For every
category of each graph (a pair for each, for the two `related` forms), what the op
returned equalled the reference, and so did the kernel's own status and, where
there was an answer, its raw output columns. On the rows picked for their edges
all four raw buffers equalled the simulator's. On the CPU, every predicate on every category, 14,368 English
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
parent picked from the list keeps its ID status and can be the next key. So the
14 times, here and below, is for going in steps: `near_join/4` uses a list of
pairs too. The join takes 25 s to compile for the GPU, the steps 0.4 s.

**They are faster too.** Median time in ms for 262,144 rows, English links: the
launch on prepared inputs (CUDA events), and in brackets end to end, from rows on
the host to results on the host:

| | with lists | without, or as one join | launch |
|---|---:|---:|---:|
| closest parent | 0.29 (2.4) | 1.57 (3.8) | 5.3 times |
| related | 0.45 (2.5) | 1.40 (3.6) | 3.1 times |
| one neighbour | 2.70 (5.3) | 39.1 (42.7) | 14 times |
| three neighbours | 24.5 (28.7) | | |

At 1,024 and 16,384 rows the first three list kernels take 0.17 ms or less, and
the trip there and back, about 1 ms, is nearly all of the time. Prolog on
the CPU sees it the other way round in one case: `related_facts/3` is quicker
there than `related/3`, 1.5 against 2.6 ms per 1,000 rows.

**In these graphs the width told more about the time than the links' shape.** At
the same width, the even links take within 15% of the time on the real ones, and
the shuffled ones too, but for `near/4`, which is 23% slower. The earlier made-up
tables fit in: this fold over pairs took 1.8 and 2.0 ms on their 32 slots
(`nearest`, note §10.9), and takes 1.7 on the 27 slots of Simple English and 0.29
on the 9 of English. This is no general rule: how a table lies in memory can
matter much more in a large batch on a wide table (#4626). What the made-up
tables didn't show is where a real width comes from.

**One category sets the width for all.** In Simple English,
`September_11_attacks` has 27 parents and no other category has over 13. Every
kernel is 27 wide for it: `related/3` is 3,367 ops, and 903 without that
category's links. `near3/8` is refused there. [WIDTH_GROUPS.md](WIDTH_GROUPS.md)
groups the categories by their number of parents, which lifts both. Timed once, the
grouped padding made one kernel up to 5.6 times faster from host to host; a kernel
for each group mostly cost more than it saved.

**When the GPU could pay.** On the same PC, SWI-Prolog on one core against the GPU
end to end, and the time to prepare the kernel (lowering, writing the PTX and
compiling it). These are estimates: SWI answered 14,368 rows, and its times are
scaled up from those.

| English links | SWI, 262,144 rows (scaled) | GPU, 262,144 rows | to prepare | even after about |
|---|---:|---:|---:|---:|
| `closest/3` | 0.49 s | 2.4 ms | 2.6 s | 1.4 million rows |
| `related/3` | 0.69 s | 2.5 ms | 2.5 s | 0.9 million |
| `near/4` | 0.95 s | 5.3 ms | 4.0 s | 1.1 million |
| `near3/8` | 3.9 s | 28.7 ms | 15 s | 1.0 million |

That is 137 to 273 times the throughput once the kernel is ready, against Prolog
working every row out again. But all the categories once, for `near3/8`, take
Prolog 0.21 s: it only visits the links that are there, where a kernel has a slot
for every link there could be. One pass over this graph is Prolog's. And the big
batch asks about the same 14,368 categories many times; while the links stay as
they are, a CPU could keep the answers and look them up. So the kernel is for more
different rows than this graph has, such as pairs in `related/3`; a larger
graph of the same width was not measured. The preparation includes the facts,
so it is paid again when they change.

**Two things not explained.** `closest_agg/3` takes 12.8 ms on the Simple English
links against 1.6 on the English ones, eight times as long for three times
the ops. It is a slowdown of the large batch: in launches of 16,384 the same rows
take 6.0 ms ([below](#splitting-the-large-batch)), as with the two aggregates of
#4635. Why is open. And `near3/8`
at 1,024 rows takes either under 1 ms or about 2.7 from one launch to the next,
more than its steady 1.8 at 16,384.

All of this is one run on one PC. The full tables are in
[results/GPU_TABLES.md](results/GPU_TABLES.md).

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

- *kernel:* the op's launch wrapper on prepared inputs, by CUDA events. It
  allocates the output buffers, so this is a little more than the kernel;
- *op:* `RowPredicateOp` on rows already on the GPU, so also its input checks,
  its allocations and putting the result together;
- *end to end:* from rows on the host to results on the host.

Table upload and compile times are recorded apart, and so are the commit and
hashes of the program, facts, rows and exports. A process over `--wall-cap-s`
(900 s) is recorded as such.

### Splitting the large batch

`--split` also times each batch in launches of fewer rows (`rows_per_launch`),
in the same process and in turn with the one launch. Before anything is timed,
every row of the largest batch is checked, unsplit and split: the kernel's own
status, its values where the row has an answer (the buffers start as junk), and
all that the op returns. So are the rows in each launch. The first process that
fails stops the run.

```bash
S=$O/split-$(date +%s); mkdir $S &&
python3 $R gpu --data wide_simplewiki --variants real --preds closest/3,closest_agg/3,related/3,near/4 \
  --R 16384,262144 --split 16384,32768 --processes 3 --out $S/simplewiki.jsonl &&
python3 $R gpu --variants real --preds closest/3,closest_agg/3,related/3,related_facts/3,near/4 \
  --R 16384,262144 --split 16384,32768 --processes 3 --out $S/enwiki.jsonl &&
python3 $R report $S/simplewiki.jsonl $S/enwiki.jsonl
```

This tests the estimate in
[When to split a batch](../../benchmarks/ptx_findall_trace/README.md#when-to-split-a-batch)
on real links **[dot]**.

**What it expected,** written before the run. From `gpu.jsonl`, one kernel of
these nine gains from launches of 16,384 rows: `closest_agg/3` on Simple English,
12.8 ms to about 7.0 (1.82). `near/4` on English stays about level (1.02), and
the other seven take longer, one launch being 0.24 to 0.82 of the estimate.

**How it is read,** also from before. Launches of 16,384 rows are the test, and
32,768 comes second. On kernel time, a split *helps* if one launch takes over 1.1
times as long in all three processes, and *costs time* if it takes under 0.9
times as long in all three. Anything else is undecided. This is a practical rule,
not a confidence interval. With fewer or more than three processes, a failed one,
one that ran something else, or a missing timing, there is no verdict.

**What it gave** (one run, Jan 1 2027, commit e24ad81b4, GTX 1660 SUPER, no wrong
row). The batch is 262,144 rows. Times and ratios are medians over the three
processes, and a ratio above 1 means that the split is faster:

| links | predicate | kernel ms: one launch | 16 launches | ratio | expected | verdict | ratio, end to end |
|---|---|---:|---:|---:|---:|---|---:|
| Simple English | `closest_agg/3` | 13.10 | 5.99 | 2.19 | 1.82 | helps | 1.99 |
| English | `near/4` | 2.71 | 1.99 | 1.37 | 1.02 | helps | 1.23 |
| English | `closest_agg/3` | 1.51 | 1.35 | 1.12 | 0.73 | helps | 1.11 |
| Simple English | `related/3` | 6.23 | 6.42 | 0.97 | 0.82 | undecided | 1.01 |
| Simple English | `near/4` | 2.59 | 2.76 | 0.95 | 0.77 | undecided | 1.04 |
| English | `related_facts/3` | 1.14 | 1.40 | 0.82 | 0.61 | costs time | 0.96 |
| Simple English | `closest/3` | 1.47 | 1.92 | 0.76 | 0.54 | costs time | 0.92 |
| English | `related/3` | 0.37 | 0.94 | 0.39 | 0.35 | costs time | 0.80 |
| English | `closest/3` | 0.25 | 0.93 | 0.27 | 0.24 | costs time | 0.75 |

- **The expected gain is there and larger:** `closest_agg/3` on Simple English is
  twice as fast, from end to end too. It acts like the slowdown of #4635, which
  splitting avoids as well. What causes either is still open.
- **The estimate missed two gains.** It was too high for the split in all nine,
  1.2 to 1.7 times what the split took in the same run, so every ratio came out
  higher than expected. It did put the nine in nearly the right order: the two
  with the highest estimates gained most, and all those below 0.65 cost time.
- **Launches of 32,768 rows** give the same three gains, smaller for two of them,
  and smaller losses.

All the numbers, by process, are in
[results/SPLIT_TABLES.md](results/SPLIT_TABLES.md).

The records behind this page are in [`results/`](results/): `check.jsonl` is the CPU
check of all four graphs in the cloud, `check_pc.jsonl` and `gpu.jsonl` are from
the PC with the GPU, and so are `split_simplewiki.jsonl` and `split_enwiki.jsonl`.
Tests: `tests/test_ptx_category_neighbours.py`.
