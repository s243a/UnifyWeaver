# Counting a closure on the GPU: the sweep lowering

**Status:** built, and run once on a card, on 31 December 2026: every count of the full English
category graph is right. See [Results](#results-on-the-card). dot reviewed the first draft
(430282a0) and the code before the run (8f1cb456); its points are folded in and marked **[dot]**.
Companion to [PTX_PREDICATE_BODIES.md](PTX_PREDICATE_BODIES.md), whose §0 keeps row
ops and whole-array programs apart. This is the second kind, for PTX.

John wants the descendant count of the full English category graph on his GPU as part of
the lowering work: declared in Prolog, transformed into the kernel, not written by hand.
The processor already takes 4.8 s for it (#4734), so speed is not the reason to build it.

## 1. The program

```prolog
:- table below/2.
below(P, D) :- broader(D, P).                      % B: D is filed under P
below(P, D) :- broader(C, P), below(C, D).         % R

:- mode(span(+, -)).
span(P, N) :- aggregate_all(count, ( below(P, D), \+ below(D, P) ), N).
```

It runs in SWI-Prolog as it stands, loops included, and is the reference
([`span.pl`](../../examples/ptx_category_neighbours/span.pl)). `:- table` is part of the
meaning: it makes the answers of `below/2` a set, so a category reached along two paths
counts once. `\+ below(D, P)` leaves out P's own loop.

The answer is a table with the count of every node 1..N, isolated ones included, for one
snapshot of the facts. `N` is given, not guessed from the links. A call such as
`span(P, 3)` is a lookup in that table and not something the sweep does **[dot]**.

## 2. What the lowering lacks

| needed | today |
|---|---|
| a recursion with no bound, over a graph with loops | the row lowering refuses it (`unbounded`), and should: a row is one thread with a bounded body |
| one answer for every node at once | row kernels answer independent rows; the array tier has `sweep_up/4`, but for one *tree*, adding floats, in JAX and PyTorch only |
| a table written by one step and read by the next | `emit_row_ptx` refuses table writes |
| words of bits: OR and population count | values are float32, exact to ±2^24 |

`core` recognises closures in two places, and neither fits as it is.
`detect_transitive_closure` takes only the forward direction. `is_transitive_closure/5`
is looser than an exact lowering can be: it accepts a base clause in one direction with a
recursive clause in the other. So the new check is its own, and strict.

## 3. From the clauses to a sweep

Read as sets, the two clauses say, over the children C of P:

    below(P) = union of  {C}  ∪  below(C)
                          B       R

So each part of the program becomes one part of the sweep:

| in the program | in the sweep |
|---|---|
| clause B | *seed*: set C's bit in P's row |
| clause R | *push*: OR a finished row into each parent's row |
| both, as the least set that satisfies them | the merge is OR, so a repeated answer changes nothing |
| `count` | population count of the finished row |
| argument order of `broader` | which end is the parent; swapped, it counts ancestors |

`:- table` alone doesn't justify the OR. The two clauses define a reachable set, and
plain tabling returns that set, each answer once **[dot]**.

**Loops.** Nodes that reach each other are collapsed into one component first.

| | the count of a node |
|---|---|
| with `\+ below(D, P)` | what lies below its component; none of its own members |
| without it | the same, plus the component's size if it is a loop: more than one node, or one linked to itself |

Either way the members do count for the parents *outside*. A loop with such a parent has
an extra row at level 0 that holds its members' bits. That row belongs to no component,
so its count is never read, and seeds stay as few as links however large the loop is.

The Prolog side checks the clauses and exports the table, its two columns, and the ops of
one link and one finished row as typed lists. Python prints PTX from those lists, as
`emit_row_ptx` does from the Circuit IR, and a simulator runs the same lists. Both take
only this one sweep, op for op and register for register **[dot]**. Accepted:

- the closure plainly tabled: no mode such as `below(_, min)`, not `subsumptive`, not
  dynamic;
- exactly one base and one recursive clause over one table, with the link in the same
  direction in both. The recursive call may stand on either side of the link;
- a table of ground facts with no rules, itself not tabled. Its other columns must be `_`,
  each on its own;
- `:- mode(p(+, -))`, one clause, and `aggregate_all(count, ...)` over the closure, with or
  without the loop test, from either end.

A directive that names one of the three predicates and isn't known, or a rule that rewrites
the program, is refused too: a mode-directed `:- table broader(_, min)` would drop facts
before SWI counts them **[dot]**. Anything else is refused by name: a join or a condition, mixed directions, a second base
clause, `below(P, C), below(C, D)`, `sum` or `max`.

## 4. The kernel: one launch for all levels

The planned version launched once per level and block: 78,516 launches. It isn't needed.
**Columns are independent**, so each *thread block* can own a slice of 256 columns and
sweep the whole graph for them. It then waits only for itself between levels, with its
own `bar.sync`. The level loop stays on the card, as John suggested.

```
slice = thread block's number                      256 columns: 4 x u64 per row
seed    for the links to seed in my slice:         atomic OR one bit into the parent's row
        barrier
for each level, children first:
    for my share of the level's rows:
        v = row's 4 words;  if all 0, next
        counts[row] += popcount(v)                 atomic add, u32
        row's words = 0                            ready for the next columns
        for each parent p:  p's words |= v         atomic OR, words of 0 skipped
    barrier
```

**Why it is right**

- *Owner.* A word of a row belongs to one thread block. In it, one thread reads and clears
  the row; the others only OR into it, and only before that.
- *Order.* A push goes to a strictly higher level, and every thread meets every barrier,
  also when it has no rows in a level. So when a level starts, its rows are finished. The
  barrier orders one block's threads and says nothing between blocks **[dot]**, which
  nothing here needs.
- *Counts* are the one thing blocks share, so their adds are atomic for the whole device.
  They are cleared once, before the first launch. They fit in 32 bits, since no count
  exceeds the number of nodes.
- *Addresses* are 64-bit throughout: a state of 2.4 GB is past what 32 bits can index.

The layout checks what the kernel takes for granted each time: levels rise along every
push, and a launch has each row once, one level at a time, and no row missing that gets
a bit.

**Why push, not pull.** dot's first review asked for parent-owned output without shared
writes. One component has 1,296,738 children, so a thread that pulls for it
holds up its whole level. Even split up, it would have to look at every child in every
block to find the few with bits. Pushing visits only the links that carry something,
and a category has few parents. The price is atomics, kept private to one thread block.

**Launches and memory.** A launch takes as many slices as fit. At 64 slices (16,384
columns) a row is 2 KB, so the graph's 1.18 million rows need 2.4 GB, and 161 launches
do it all. Links and lists add about 0.2 GB.

**Which rows to visit.** The host works this out exactly, and doesn't guess: it is the same
sweep with one column for each launch, in NumPy. That took 0.7 s on a stand-in of full
size. #4734's log gives 7.4 million rows over the launches at this width, in place of 190
million. Each of them is looked at by all 64 thread blocks, and most find nothing there.
That was with the processor's order of columns; this layout's own number wasn't logged.

**Column order.** Counts don't depend on which node has which column, but the work does.
A node hangs under its lowest parent, and what hangs together sits side by side. On the
two slices of the graph that means 1.2 to 1.4 times the visits of a depth-first order and
about half those of a shuffled one. It is kept because NumPy can do it level by level.

**Expected cost, and what came.** By the log and the slices' trend, about 15 GB of row
reads and 5 GB of pushed bits. The guess was some tenths of a second at the card's rates if
atomics kept up. It took 1.0 s. Preparing the graph on the host was expected to take longer,
and did.

## 5. What is built

| file | |
|---|---|
| `src/unifyweaver/targets/ptx_closure_sweep.pl` | checks the clauses, exports the sweep |
| `src/unifyweaver/targets/wam_circuit_py/ptx_sweep.py` | `Layout`, `emit_sweep_ptx`, `simulate`, `SweepOp` |
| `scripts/ptx_sweep.pl` | command line, like `ptx_rows.pl` |
| `examples/ptx_category_neighbours/span.pl`, `gpu_check_sweep.py` | the program, and its check on NumPy or a card |
| `tests/test_ptx_closure_sweep.pl`, `tests/test_ptx_sweep.py`, `tests/ptx_interpreter.py` | the tests |

**Tests, no GPU**

- *Four ways to one answer.* SWI running the program, walks from each node, the simulator
  and the printed PTX agree on every node of small graphs: loops in loops, self-links,
  repeated links, diamonds, isolated nodes. Both forms of the count and both directions.
- *The printed PTX* runs in an interpreter behind a stand-in for the CUDA driver, so the
  code that launches it is tested too. Threads of all blocks take turns at random. It
  keeps, for each word, who touched it and in which barrier phase, and stops on a race, an
  atomic of too small a scope or of another width, a read or write outside a buffer, an
  unaligned one, a register not yet written, a loop with no end, or a thread that leaves
  while others wait. It knows only the exact instructions printed, and one barrier.
- *Faults put in on purpose*, 23 of them, are all caught: among them a missing barrier,
  threads that leave early, a wrong row stride, a row visited twice or not at all, two
  levels at once, seeds in the wrong place, counts not cleared, a count that isn't atomic
  or only for one block, and a write beside a buffer.
- *Sizes.* 255, 256, 257 and more columns, a smaller last launch, the same launches twice.
- *Other names.* The nodes renumbered and the links shuffled: the counts move with them.
- *Both slices* match `descendants.py` on every node, through the simulator.
- *Full size.* A stand-in with 2.6 million nodes and 9.9 million links goes through the simulator in
  161 launches, and its counts have the hash that #4734's program gives. It has 46 levels and no
  loops; long chains, loops and a node with 4,898 children are among the small graphs.
- `ptxas` accepts the kernel. That shows it is well formed, not that it is right.

What this can't show is a real card's timing, or a mistake in how the interpreter reads
PTX's rules. That is what the run was for.

**On the card,** two commands. Each run needs John's yes:

```bash
G=examples/ptx_category_neighbours/gpu_check_sweep.py
python3 $G small --out NEW_1 --commit HASH
python3 $G full data/benchmark/enwiki_named/category_parent.tsv --after NEW_1 --out NEW_2 --commit HASH
```

`small` goes through the small graphs, both forms of the count, both directions and both
slices. `full` starts only if every count of `small` was right, by its receipt and its log,
at the same commit and with the same kernels. It runs the full graph once. The file, its numbers of categories, links,
components and levels, and the hash of the counts are the ones from #4734, and are in the
code.

Each command watches a process of its own, driver and compiling included, and stops it for
good after 10 minutes or over 5 GB of memory, sampled ten times a second **[dot]**. It doesn't
start on changed files, another commit, a busy processor or card, a second card, or too
little memory, and it leaves 1 GB of the
card's memory free, looked at again once everything is in place. The receipt is written
before the card is touched. It says `failed` only for a wrong answer or a write outside a
buffer, and `incomplete` for a limit, a signal or the driver. Nothing is tried twice.

### Results on the card

One run at 8f1cb456 on John's GTX 1660 SUPER (6 GB, driver 591.74, WSL2), with nothing else
heavy running. Both receipts say `complete`; they and the full run's log are in
[`results/gpu_closure_sweep.jsonl`](../../examples/ptx_category_neighbours/results/gpu_closure_sweep.jsonl).

- **`small`:** every count of every case right, five runs each. 20 s in all.
- **`full`:** 2,624,238 counts, and their hash is the one #4734's program gave on the
  processor. They add up to 12,328,088,615.

| full graph, one run | seconds |
|---|---:|
| reading and checking the file | 11.85 |
| preparing the graph on the host (loops 4.9, levels 1.5, columns 1.8, rows 2.6) | 11.15 |
| compiling and uploading | 0.31 |
| the run: clearing, lists, launches, reading back | 3.07 |
| of that, the 161 launches and the wait for each | 1.03 |
| **links in memory to counts** | **15.0** |

The state took 2.41 GB, and 2.84 GB of the card stayed free. The longest launch took 11.9 ms.

**Is it faster?** Not as a whole: #4734's processor program needs 4.8 s from links to counts,
a median of five, and its plan asked a GPU for 1.6 s. What costs most here is preparing the graph
in NumPy and Python, where the other program uses C++. For the same graph again, one layout is
enough. Of the run, 2.04 s lie outside the launches. They hold clearing the state, building and
sending each launch's lists, and reading the counts back, and how much each takes wasn't
measured **[dot]**. The parts add up to 14.5 s, and the other 0.5 s isn't accounted for.

One run gives no spread, so these are the times of that run and not a benchmark. It shows that
the lowered kernel is right on this graph and card. It is no proof, and says nothing of speed
elsewhere. The log of `small` isn't kept here, only its receipt with the log's hash.

## 6. Open: exact, KMV or HyperLogLog as a setting?

**[John]** asked if they will be parameters of the most-specific-parent predicate. He isn't
saying that is best. No such setting exists today.

- **The parent predicate** (`closest_span/3`) reads a finished column, `spans/4`, and never
  sees how it was made. A setting there would have nothing to act on.
- **The counting step** is where the methods differ, and there only in the state of a row
  and its merge: bits with OR, HyperLogLog's registers with max, KMV's smallest hashes with
  a merge that keeps k. All three merges ignore repeats, which a graph with diamonds needs.
  HyperLogLog splits into slices as bits do. KMV doesn't: the k smallest need the whole row.
- **Not in the method list.** Those methods must all give the definition's answer
  (addendum §4). A sketch gives another one: for 0.1 to 0.2% of the categories with several
  eligible parents it picks a larger parent (#4734). Picks that change between equals come on top.

So I suggest a setting on the counting step, `count(exact)` by default and `count(hll(4096))`
or `count(kmv(512))` only when written out. The table then records the method, its parameters,
the seed, and the hash and node order of the graph **[dot]**. dot agrees with both. This
version accepts `count(exact)` only and refuses the others by name.

## 7. Not in this version

Preparing the graph on the card, sketches, other merges (sums or maxima over a graph),
closures joined with other goals (section 8 plans one), and offering the sweep in `ptx_predicate/2`'s method
list beside `lowered(rows)`.

## 8. Next: count, then pick the parent

**Status:** a plan, nothing built. **[John]** chose it on 31 December 2026: the counts stay on
the card and pick each category's closest parent there. Today that step (`closest_span/3`)
reads `spans/4`, a column of counts worked out beforehand.

### The program

Added to `span.pl`'s clauses:

```prolog
:- mode(children(+, -)).
children(P, W) :- aggregate_all(count, broader(_, P), W).

:- mode(closest(+, -)).
closest(X, P) :-
    aggregate_all(min(N, P1),
                  ( broader(X, P1), children(P1, W), W >= 2, W =< 32, span(P1, N) ),
                  min(_, P)).
```

Of X's parents with 2 to 32 children, the one with the fewest categories below it. This is
the rule of `closest_span/3`, whose cap is 32. SWI-Prolog's `min(N, P1)` keeps the first
answer of a tie and fails with no answer, so the first link in fact order wins, and a category
with no such parent has no answer. `closest_span/3` says the same with `findall`, `nth0` and a
fold over `closer/3`. The one clause is easier to check and needs no step predicate.

### Why not the row lowering

It is the right shape, one answer per row, but its tables are wrong for this graph. It turns
facts into dense columns through Prolog lists, a column for every place a parent can have, and
unrolls the body over the places. That suits the slices. Here it would mean 2.6 million rows for
each place, nearly all empty, written out as JSON. Its tables are also fixed when the
kernel is made, and the counts exist only later, on the card. Giving it tables that arrive at
run time and links stored one after another is worth doing, but it is a larger change to every row
kernel, and this step doesn't need it.

### From the clause to a second kernel

A *gather*: one thread per category goes over its own links, in fact order, and keeps the best.
The Prolog side checks the clauses and exports typed ops for one link:

| in the program | op |
|---|---|
| `broader(X, P1)` | the loop over X's links |
| `children(P1, W)` | `[ld_count, w, children]` |
| `W >= 2`, `W =< 32` | `[skip_unless, ge, w, 2]`, `[skip_unless, le, w, 32]` |
| `span(P1, N)` | `[ld_count, n, span]` |
| `min(N, P1)` | `[keep_min, n]`: strictly smaller only, so the first of a tie stays |

- **The join.** The sweep's counts are per component. A node finds its own through
  `row_of[node]`; a node with no row has nothing below it, which is 0. That array is
  `Layout`'s and is uploaded once. The counts are read in the buffer where the sweep left
  them, after its last launch has ended, and nothing else writes there.
- **`children/2`** counts facts, a repeated link twice, as SWI does. The sweep drops repeats,
  so this number comes from the links as given: `np.bincount` on the host, then uploaded.
- **The links** are stored by category, in fact order, repeats kept.
- **The answer** is u32 per category: the parent's number, or 0 for no answer.

Nothing is shared and written, so there are no atomics and no barriers. All values are u32
and compared as unsigned. The added arrays take about 82 MB on the full graph, and are
in place before the sweep's state is sized.

### What is accepted

One clause as above: a link from X; then, in any order that binds before it reads, counts of the
parent and comparisons (`<`, `=<`, `>`, `>=`) of such a count with a whole number; `min` of one of
those counts with the parent as its witness. The counts are `span/2`'s kind, accepted by the
sweep's own check with the loop left out, or a plain count of the same table's links into the
node. All of it over one table. Refused by name: `max`, a sum, a second table, a condition on
X, a count with the own loop included, two different closures, a key that isn't a single count.

### Checks

- *No GPU.* SWI running the whole program, a plain Python loop, the simulator, and the printed
  PTX in the interpreter agree on every category: the small graphs of section 5 and random ones,
  with ties, repeated links, 1, 2, 32 and 33 children, parents on a loop, self-links, and
  categories with no parent or none that fits. On both slices also `descendants.py`'s `BySpan`.
  Faults put in on purpose: `=<` for `<` in `keep_min`, links out of order, a shifted
  `row_of`, a missing default, signed comparison, counts of the run before.
- *Full size, no GPU.* The stand-in's picks through the simulator, against the C++ program's rule.
- *On the card*, one run if John says yes. The counts must have #4734's hash. The picks must
  equal a separate NumPy answer worked out from those counts, and give #4734's four numbers:
  2,157,657 categories with a parent that fits, 1,459,379 with several, 318,686 that differ from
  the pick by fewest children, 9,209 of those with equal spans. #4734 kept no hash of its picks.

### What it gains

One program from links to parents, with no count leaving the card in between, and picks that a
later kernel can read there. It won't be noticeably faster: the gather is 9.9 million links, and
preparing the graph still takes 11 of the 15 seconds. It doesn't make the fewest descendants the
default for choosing a parent either. That waits for the blind comparison.
