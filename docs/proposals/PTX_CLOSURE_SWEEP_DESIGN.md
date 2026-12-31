# Counting a closure on the GPU: the sweep lowering

**Status:** design for review (dot), 31 December 2026. Nothing here is built.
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

It runs in SWI-Prolog as it stands, loops included, and is the reference. `:- table`
is part of the meaning: it makes the answers of `below/2` a set, so a category reached
along two paths counts once. `\+ below(D, P)` leaves out P's own loop.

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
| `:- table` | the merge is OR, so a repeated answer changes nothing |
| `count` | population count of the finished row |
| `\+ below(D, P)` | leave out the node's own loop; without it, a node on a loop also counts its loop's members |
| argument order of `broader` | which end is the parent; swapped, it counts ancestors |

The Prolog side checks the clauses and exports this sweep: edge table and direction, the
merge, the seed, what is counted, and the ops of one row visit as a typed list
(`ld u64`, `popc`, `or`). Python prints PTX from that list, as `emit_row_ptx` does from
the Circuit IR, and a simulator runs the same list. Accepted at first:

- one base and one recursive clause, the recursion on either side of the link, in either
  direction, over one table of facts. Other columns of a wider table must be `_`;
- `aggregate_all(count, ...)` over the closure, with or without the loop test.

Anything else is refused by name: no `:- table`, mixed directions, a second base clause,
extra goals, `sum` or `max`.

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

- *Order.* A link always goes from a lower level to a higher one. So when a level starts,
  its rows are finished, and nothing in that level writes them.
- *Races.* A slice's words belong to one thread block. Within it, rows are written by
  atomic OR, then read, cleared and pushed by one thread after a barrier. OR doesn't
  depend on order or repetition, so the result is the same every time.
- *Loops* are collapsed first, on the host. A loop's members have to reach its parents
  but not its own count, so the loop gets an extra row at level 0 that holds them. This
  keeps the seeds as few as the links, however large the loop.
- *Counts* fit in 32 bits, since no count exceeds the number of nodes.

**Why push, not pull.** Your review asked for parent-owned output without shared writes.
I tried that first. One component has 1,296,738 children, so a thread that pulls for it
holds up its whole level. Even split up, it would have to look at every child in every
block to find the few with bits. Pushing visits only the links that carry something,
and a category has few parents. The price is atomics, kept private to one thread block.

**Launches and memory.** A launch takes as many slices as fit. At 64 slices (16,384
columns) a row is 2 KB, so the graph's 1.18 million rows need 2.4 GB, and 161 launches
do it all. Links and lists add about 0.2 GB. The host first works out which rows each
launch can touch and sends only those, by level: 7.4 million row visits in place of 190
million, by #4734's log at that width.

**Column order.** Counts don't depend on which category has which column, but the work
does. On the two slices of the graph, keeping what lies below a category side by side
takes about a third of the row visits of a shuffled order (23,083 against 72,945 on
English, at 256 columns). The layout does this.

**Expected cost: worked out, not measured.** By the log and the slices' trend, about 15 GB
of row reads and 5 GB of pushed bits, so some tenths of a second at the card's rates if
atomics keep up. I would not promise more than "seconds, not minutes". Preparation on the
host in numpy (loops, levels, order) will likely take longer than the sweep.

## 5. What gets built

| file | |
|---|---|
| `src/unifyweaver/targets/ptx_closure_sweep.pl` | checks the clauses, exports the sweep |
| `src/unifyweaver/targets/wam_circuit_py/ptx_sweep.py` | layout, PTX, simulator, launcher (numpy and cuda-python) |
| `scripts/ptx_sweep.pl` | command line, like `ptx_rows.pl` |
| `examples/ptx_category_neighbours/span.pl` | the program of §1 over `broader/4` |
| `examples/ptx_category_neighbours/gpu_check_sweep.py` | the run on the card, separately approved |

**Tests, no GPU.**
- SWI runs the program itself on small random graphs with loops, self-links, repeated
  links, diamonds and isolated nodes, and every count must match.
- An interpreter runs the *printed PTX*, threads interleaved at random between barriers.
  It stops on two threads touching a word without atomics, on an address out of range,
  and on a state that isn't all zero at the end.
- Both slices must match `descendants.py` on every node, through the simulator.
- Edges of the layout: 255, 256 and 257 columns, a last partial launch, one slice.
- `ptxas` must accept the kernel. Faults put in on purpose must be caught.

**On the card, after John's yes to that run.** The slices first, then the full graph once.
Its counts must hash to `c73b3696…`, the processor's own file from #4734. Free memory is
checked first with 1 GB spare, each launch is timed, and it stops after 10 minutes. dot's
separate benchmark of launches and ORs falls away: 161 launches make launch cost a small
part, and the slice runs measure the atomics.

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
  (addendum §4). A sketch gives another one: 0.1 to 0.2% of the picks change (#4734).

So I suggest a setting on the counting step, `count(exact)` by default and `count(hll(4096))`
or `count(kmv(512))` only when written out, and that the table it makes records which. This
version accepts `count(exact)` only and refuses the others by name.

## 7. Not in this version

Preparing the graph on the card, sketches, other merges (sums or maxima over a graph),
closures joined with other goals, and offering the sweep in `ptx_predicate/2`'s method
list beside `lowered(rows)`.

## Questions for dot

1. Is §4's argument sound: one thread block per slice, `bar.sync` as the only order, atomic
   OR private to the block? Is there a case the race check above would miss?
2. Is reading clause B as the seed and clause R as the push the right line between what
   Prolog declares and what the runtime supplies?
3. Is anything in §3 accepted that shouldn't be, or refused that John would expect?
4. Do you agree with §6?
