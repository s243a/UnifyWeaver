# Counting a closure on the GPU: the sweep lowering

**Status:** built, and run once on a card, on 31 December 2026: every count of the full English
category graph is right. See [Results](#results-on-the-card). Section 8 adds the choice of a
parent by those counts, and section 9 prepares the graph in C++, each run once too. Keeping both right while
links change is a design of its own, [PTX_SWEEP_DIFFS_DESIGN.md](PTX_SWEEP_DIFFS_DESIGN.md). dot reviewed the first draft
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
| `src/unifyweaver/targets/wam_circuit_py/ptx_sweep.py` | `Layout`, `emit_sweep_ptx`, `simulate`, `SweepOp`; for section 8 `Gather`, `emit_pick_ptx`, `simulate_pick`, `PickOp` |
| `src/unifyweaver/targets/wam_circuit_py/sweep_layout.cpp`, `sweep_layout.py` | the same `Layout` made in C++ (section 9) |
| `scripts/ptx_sweep.pl` | command line, like `ptx_rows.pl` |
| `examples/ptx_category_neighbours/span.pl`, `closest.pl`, `gpu_check_sweep.py` | the programs, and their check on NumPy or a card |
| `tests/test_ptx_closure_sweep.pl`, `tests/test_ptx_sweep.py`, `tests/ptx_interpreter.py`, `tests/test_sweep_layout.py` | the tests |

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
closures joined with other goals than a pick by their count (section 8), and offering the sweep in `ptx_predicate/2`'s method
list beside `lowered(rows)`.

## 8. Count, then pick the parent

**Status:** built, and run once on a card on 1 January 2027 (UTC): every pick is right. See
[Results of the pick](#results-of-the-pick). **[John]** chose it on 31 December 2026: the counts
stay on the card and pick each category's closest parent there. Before, that step
(`closest_span/3`) read `spans/4`, a column of counts worked out beforehand. dot reviewed the
plan (54eda038) and the code (099cb25c); its points are marked **[dot]**.

### The program

[`closest.pl`](../../examples/ptx_category_neighbours/closest.pl), read after `span.pl`:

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
kernel is made, and the counts exist only later, on the card. Tables that arrive at run time,
with links stored one after another, would help every row kernel. They are a larger change and
a step of their own **[dot]**.

### From the clause to a second kernel

One thread per category goes over its own links, in fact order, and keeps the best. The Prolog
side checks the clause and exports typed ops for one link, in the order of the goals:

| in the program | op |
|---|---|
| `broader(X, P1)` | the loop over X's links |
| `children(P1, W)` | `[ld_count, r0, degree]` |
| `W >= 2`, `W =< 32` | `[skip_unless, ge, r0, 2]`, `[skip_unless, le, r0, 32]` |
| `span(P1, N)` | `[ld_count, r1, closure]` |
| `min(N, P1)` | `[keep_min, r1]`: strictly smaller only, so the first of a tie stays |

- **The join.** The sweep's counts are per *component*. `Gather` works out
  `row_of = row[comp]`, one number per category in the order of their numbers **[dot]**. A
  category whose component has no row has nothing below it, which is 0. That is told by a mark
  that is looked for before any address is made, since row 0 is a real row **[dot]**. It holds
  only for a count with the loop left out, so a pick by the other count is refused. The
  counts are read in the buffer where the sweep left them, and only after a whole sweep that
  wrote nothing beside its buffers **[dot]**.
- **Repeats.** `children/2` counts facts, a repeated link twice, and `closest/2` goes over it
  twice, as SWI does. Both take the links as given, in their order. Only the sweep drops
  repeats **[dot]**.
- **The answer** is u32 per category: the parent's number from 1, or 0 for none. Every thread
  writes its own, 0 included. The buffer is filled with a mark before, so one that wasn't
  written shows **[dot]**.

Nothing that is written is shared, so there are no atomics and no barriers. The added arrays
take about 82 MB on the full graph, and are in place before the sweep's state is sized.

**Accepted:** one clause as above. The link from X comes first. Then come counts of the parent,
and comparisons (`<`, `=<`, `>`, `>=`) of a count already read with a whole number that fits
u32, in the order written. Last, `min` of one of those counts, with the parent as its
witness. The counts are one closure, through the sweep's own check, and at most one plain count
of the facts that name the parent in one column. All over one table. Refused by name: `max`,
a second table, a condition on X or on the parent, a comparison before its count, a constant
outside u32, a closure with its own loop counted, two counts of a kind, a key that isn't a count.

### Checks

**No GPU.** On every category of small and random graphs, SWI running the whole program, the rule
by hand, the check's own reference, the simulator, and the printed PTX in the interpreter agree.
The graphs have ties, 1, 2, 32 and 33 children, repeats that cross a limit, parents on a loop
with no row, self-links, a real row 0, and categories with no parent that fits. On both slices the
picks are also those of `descendants.py`'s `BySpan`. One op runs on two graphs in turn, and a
sweep that stopped half way leaves nothing to pick from. 17 faults put in on purpose are caught:
among them the last of a tie, links from the last, each limit one off, repeats not
counted, row 0 and no row mixed up, rows one on, an answer not written, a thread too many.

**Full size, no GPU.** The stand-in of section 5 went through the sweep's and the pick's simulators. Its
2,230,956 picks are the reference's, one by one, and their four numbers (below) are the ones that
#4734's C++ program gives for it. It has no loops and no repeats, which the small graphs do.

**On the card,** the commands of section 5, each with John's yes. `small` now has the picks too.
`full` runs the sweep and the pick once. The counts must have #4734's hash first. Then
every pick is compared with one worked out from the facts as read and those counts, without the
kernel's arrays or ops **[dot]**. The hash of that answer is logged before the card's picks are.
They must also give #4734's four
numbers: 2,157,657 categories with a parent that fits, 1,459,379 with several, 318,686 that
differ from the pick by fewest children, 9,209 of those with equal spans. "Several" goes by
links, so a repeat would count; this graph has none **[dot]**. The receipt says `complete` only if
the log has the counts, the right picks and the card's picks once each with these values, the two
files match them, and the code is still the named commit at the end **[dot]**.

### Results of the pick

One run at ea72438f on the card and machine of section 5. Both receipts say `complete`. They, the
full run's log and `small`'s lines for the two slices follow the first run's in
[`results/gpu_closure_sweep.jsonl`](../../examples/ptx_category_neighbours/results/gpu_closure_sweep.jsonl).

- **`small`:** every count and every pick of every case right.
- **`full`:** the counts have #4734's hash again. All 2,624,238 answers are the reference's, 0 for
  the 466,581 categories with no parent that fits, and #4734's four numbers come out. The hash of
  the picks is now known: `210d1ff6`, in full in the log.

| full graph, one run | seconds |
|---|---:|
| preparing the graph on the host (loops 2.6, levels 1.1, columns 1.7, rows 2.3, links 0.4) | 8.29 |
| compiling and uploading | 0.21 |
| the sweep: clearing, lists, 161 launches (1.04) | 2.72 |
| the pick, one launch and the wait for it | 0.006 |
| **links in memory to picks** | **11.44** |

The pick's launch and the wait for it took 6.2 ms, without reading the picks back. The sweep's longest
launch took 10.2 ms. 2.75 GB of the card was free once everything was allocated. The parts add up to
11.2 s, and the rest isn't accounted for.

These times can't be set beside the others as they stand **[dot]**:

- **The first run, 15.0 s.** Its clock stopped after the host had turned the counts of components into
  counts of categories. This one stopped once the picks were read back and the margins checked, before
  any counts were. Of the 3.6 s between them, 2.9 s lie in preparing the graph. They are single runs with
  different ends, so this shows neither a speed-up nor how far runs vary.
- **#4734's processor program, 4.8 s.** That is for the counts only, without picks.

### What it is for

One program from links to parents, with no count leaving the card in between, and picks that a
later kernel can read there. Preparing the graph stays the largest part, and is section 9's. This
doesn't make the fewest descendants the default for choosing a parent. That waits for the blind
comparison.

## 9. Preparing the graph in C++

**Status:** built, and run once on a card on 1 January 2027: every count and pick is right, 4.13 s from
links to counts. See [Results in C++](#results-in-c). **[John]** chose it on
1 January 2027: preparing the graph took 11.15 of the 15.0 s in the first run, 8.29 of 11.44 in the
second, and the card's launches 1.0 s in both.

`sweep_layout.cpp` makes what `Layout` makes, number for number: loops collapsed (Tarjan's
algorithm, no recursion), levels, columns, rows, pushes, seeds, and the rows of every launch. It
also groups `Gather`'s links. `sweep_layout.py` builds it with g++ or clang++ on first use and calls
it through `ctypes`. It sits beside the runtime and is no lowering rule: the Prolog program, the
typed ops, the printed PTX and the order of the launches are the same as before **[dot]**.

- **NumPy stays the definition.** The C++ is tested against it, and it is what there is without a
  compiler. `prepare("auto")` turns to it and says why. `Native()` and `prepare("native")` never do:
  they raise `Unavailable` **[dot]**. `gpu_check_sweep.py` asks for C++ by default, and without a
  compiler its verdict is `incomplete`. `--prepare numpy` asks for the other.
- **The boundary.** Fixed-width numbers, a length for every array, a status as the result, and no
  exception past it. Sizes are checked before they are narrowed. Every call looks at all the
  indices that it goes by before it uses one, also after the layout was checked once; the arrays are
  read-only besides **[dot]**. An array that is written is given with its room, and another size is
  refused. The caller owns every array; what the library holds between two calls is freed in a `finally`.
- **The launches' rows** are made 64 launches at a time, and checked before the first of them goes
  out. So a narrower launch, which makes more of them, takes no more memory at once **[dot]**.
- **The library** is kept under the hash of the source, the flags, and the compiler's path, version
  and own file. Any place for it has to be a folder that nobody else can write to or replace, and the
  file in it a plain one of the user's own. The user's cache is not used if it isn't like that; a
  folder that is named is refused **[dot]**. The library's hash is stored with it and checked before it
  is loaded, which finds damage and is no proof of who made it: the folder is what keeps others out.
- **The check** builds its own library in a new folder of the run, loads it a second time, and logs
  both with their times, the compiler and the hashes. `full` starts on the graph only with the library
  that `small` had, down to the hash of the built file **[dot]**.

### Checks

- *The same arrays* as NumPy's, launches too: random graphs with many and few loops, every graph of
  section 5 and section 8, both slices, sizes at the edges, one loop of 5,000, a chain of 3,000, and
  the full-size stand-in below. The same refusals, in the same words.
- *A proof from the links alone.* `certify` takes a layout, whoever made it, and checks it against
  the definition: every node of a loop reaches the others by links inside it, each level is one over
  its highest child, so no two components reach each other, and every push and seed is there as
  often as it should be. Every array's length, kind and range is looked at first. `certify_gather`
  does the same for what the pick reads, from the facts as read: each fact once, repeats too, in
  their order, the numbers of children, and each category's row **[dot]**. `full` does both after the
  time is taken, and its receipt isn't `complete` without them. NumPy's layout isn't made again for it.
- *What a launch visits* is checked to be enough and in order: each row once, a level at a time, and
  every row that gets a bit. A row too many would do no harm, and only the comparison with NumPy
  would show it.
- *Arrays damaged on purpose:* `certify` catches 19 faults in the layout, each array too short, too
  long, out of range or of another kind, and `certify_gather` 15 more. The library catches bad
  ranges, and lists that leave out a row, visit one twice or mix levels **[dot]**.
- *Sanitizers.* `tests/sweep_layout_faults.cpp` runs about 3,000 graphs under address and
  undefined-behaviour checks, a chain and a loop of 200,000, links outside, sizes that don't fit,
  the same graph again with the first allocation failing, then the second, and so on, and about
  8,000 damaged layouts and lists handed straight to the calls that go by them **[dot]**.
- *The answers.* Simulated counts and picks on these layouts match walks and the rule by hand. On the
  full graph the picks also have to have the hash that the second run found right.
- *The whole check, full size, no GPU.* `small` and then `full` ran on the stand-in below, with the
  simulator in the card's place, and ended `complete`. All 2,626,599 counts have the hash that #4734's
  program gives for that file, the picks are the reference's with #4734's four numbers, and both
  proofs held. Unlike section 5's, this stand-in has loops, one of 1,622 categories.

### How long it takes

One cloud core (Xeon, 2.1 GHz), the stand-in of section 5 with loops and long chains added: 2,626,599
nodes, 9,917,644 links, 323 loops, 273 levels. Links in memory to all that a run sends, five
times in C++ and once in NumPy:

| seconds | NumPy | C++ |
|---|---:|---:|
| the layout and the pick's links | 13.5 | 2.9 (2.8 to 3.0) |
| of that, the pick's links | 1.8 | 0.5 |
| the rows of the 161 launches, with their check | 3.15 | 1.04 (1.01 to 1.09) |

The first use adds 1.3 s to compile, later ones 2 ms. For one preparation the process held at most 0.9 GB, where NumPy
held 1.7; 53 MB of it are the rows of 64 launches. The full-size proofs take 2.8 and 1.1 s, outside
the time that counts.

### Results in C++

One run at 22c3705e on the card and machine of section 5, with nothing else heavy running. Both receipts
say `complete`. They and the full run's log are the last lines of
[`results/gpu_closure_sweep.jsonl`](../../examples/ptx_category_neighbours/results/gpu_closure_sweep.jsonl).

- **`small`:** C++ and NumPy gave the same arrays and launches in every case, both proofs held, and every
  count and pick was right.
- **`full`:** the counts have #4734's hash and the picks the one of section 8. Both proofs held (5.2 s,
  after the time was taken). `full` had the same library as `small`, and the kernels are those of section 8.

| full graph, one run | seconds |
|---|---:|
| preparing the graph on the host (loops 0.94, levels 0.41, columns 0.15, rows 0.35, the pick's links 0.21) | 2.30 |
| compiling the kernels and uploading | 0.20 |
| the sweep: clearing 0.01, lists 0.37, sending 0.04, 161 launches 1.00 | 1.41 |
| **links in memory to counts on the card** | **4.09** |
| **.. to counts per category in the host's memory** | **4.13** |
| **.. to those and the picks** | **4.14** |
| the file to all of it | 13.82 |

The three totals are read from one clock. About 0.2 s before the sweep isn't accounted for. Building the
library took 1.12 s and loading it again 4 ms, before the clock starts. The child process's own peak
was 1.175 GB when the picks were done and 2.433 after the proofs. The watchdog saw 2.55 GB at most over
the whole run.

**The plan's bar** was 6 s or less to the counts in memory **[dot]**, and 4.13 is under it.

**Beside the other runs.** Each is a single run, so the differences are not benchmarks **[dot]**:

- *The second run, 11.44 s.* That clock stopped after the picks and left out reading the counts, which this
  one's 4.14 s includes. Preparing the graph took 8.29 s then and 2.30 now. The sweep took 2.72 s and now
  1.41, with launches of 1.04 and 1.00, so nearly all of that difference is outside the launches. The
  second run didn't time the parts of that, so it can't be split further; the lists take 0.37 s now.
  NumPy's preparation itself took 11.15 s in one run and 8.29 in another, so runs differ by seconds.
- *#4734's processor program, 4.8 s.* That is a median of five on 8 threads, for the counts alone, and
  4.13 s is one observation on the card. They are of comparable size. This is no measured speed-up.

Reading the file, 9.7 s, is now the largest part of the whole.

**Next to the updates.** [PTX_SWEEP_DIFFS_DESIGN.md](PTX_SWEEP_DIFFS_DESIGN.md) gives `Layout` a column for
some `wanted` nodes only. That is NumPy's alone: the library has a column for each node, and its calls and
`certify` refuse any other layout. The updates, and the whole recounts among them, still prepare their graphs
in NumPy. The run above was before the two were joined.

**Not in this version:** C++ for the updates, reading the file faster, sorting on several threads, preparing on the card.
