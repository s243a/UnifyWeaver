# Counting descendants: the ways compared, and where each step runs

**Status:** a comparison of what was built up to 1 January 2027, and a sketch of what could come next. Nothing
in sections 5 to 7 is built, beyond a small Prolog program that runs. **[John]** asked for the comparison, and
the ideas marked with the name are John's.

The question is the same each time: for every category of English Wikipedia, how many distinct categories lie
below it, and which parent is the closest by that count. The graph has 2,624,238 categories, 9,914,840 links
and 323 loops. Two Prolog programs state it, [`span.pl`](../../examples/ptx_category_neighbours/span.pl) and
[`closest.pl`](../../examples/ptx_category_neighbours/closest.pl), and SWI-Prolog runs them as they stand.

## 1. In short

- **From scratch, the processor and the card are level:** 4.8 s and 4.1 s, and preparing the graph is most of it
  on both.
- **By diffs, one moved category takes 92 ms** on the card, in place of a fresh start.
- **Much of that gain is the diff rule's and not the card's.** The rule works on a processor too, and nobody has
  built that. It is the missing row of the table, and it may be as fast for single moves.
- **Of the three, only the two kernels come from Prolog.** The processor's program and all preparation are by hand.
- **All the ways can be said in Prolog,** the diff rule included, in a program that runs. What is missing is a
  lowering for it, and a declaration of what runs where.

## 2. The ways

| | what it does | prepares the graph | state |
|---|---|---|---|
| **1** | the processor alone: short lists for small categories, rows of bits for the others | C++ | merged, #4734 |
| **2** | the card counts from scratch, over links packed without gaps | NumPy, or C++ in draft #4755 | merged, #4739 and #4752 |
| **3a** | the card keeps the parents in rows with room to spare **[John]**; the host works out what changed | NumPy | run once, #4766 |
| **3b** | the same, with that step compiled | C++ | not built |
| **4** | only the diff goes to the card, which works out the rest **[John]** | the card | not built |

1 and 2 are one algorithm in two places: collapse the loops, go up the levels, OR the children's rows, count the
bits. Way 1 has one addition, the short lists. 3a and everything after it is another algorithm, which
changes finished counts and never starts over ([its design](PTX_SWEEP_DIFFS_DESIGN.md)).

## 3. What was measured

All on John's PC (i7-10700KF, GTX 1660 SUPER), from links in memory. Every
answer that a way gives was right.

| way | time | of that, preparing | how often measured |
|---|---|---|---|
| 1, 8 threads, counts only | 4.8 s | 3.1 s | median of five |
| 2, NumPy, counts and picks | 11.4 s | 8.3 s | one run |
| 2, C++, counts and picks | 4.1 s | 2.3 s | one run, in #4755 |
| 3a, one category moved | 92 ms, 90% within 128, slowest 3.5 s | 57 ms | 200 moves in one run |
| 3a, 1,000 small ones at once | 1.3 s | 1.0 s | 3 batches in the same run |

The rows are not benchmarks of each other. "Preparing" is loops and rows in 1, the same and the pick's links in 2,
and the searches with their two small layouts in 3a. 3a also needs 12.8 s once, to start from nothing.

**What the table can't show.** From 2 to 3a two things changed at once: the rule, and where the tables live. For a
single move the card does little: two sweeps over some 3,800 rows each, and a pick for all categories.

| a single move, ms | the card, measured on the PC | a processor, measured in the cloud |
|---|---|---|
| the two sweeps | 13 | 4 to 8, in NumPy |
| the pick, all categories | 22, in stretches of 4 to 43 | 57, compiled, 4 threads; 160 with one |

The cloud machine is a slower one with four cores, and its graph a stand-in of the same size. So the second column says
only that a processor isn't out of the running. It also needn't pick for all: a move changes some 7,000
categories' choices at the median on the stand-in, and by proportion that is well under 1 ms.

**So where does the card earn its place?** From these numbers, not yet in single moves. It could in many changes
at once, in questions over all categories after each change, and where other work on the card needs the counts there.
A way 3 on the processor would settle it, and 3b builds the larger part of that.

## 4. What comes from Prolog today

| | stated in Prolog | generated from it | by hand |
|---|---|---|---|
| the answer, all ways | `span/2`, `closest/2` | | |
| way 1 | | nothing | all of it |
| way 2 | | the sweep and the pick, as PTX | loops, levels, rows, uploads, order of the launches |
| way 3a | | the same two; the pick has a test for gaps more | the searches, the small layouts, the writing kernel, the padded rows, all or nothing |

The program is the reference in every test. But for way 1, and for the host's part of the others, it checks the code and
doesn't make it.

## 5. All of it in Prolog

[`ways.pl`](../../prototypes/closure_ways/ways.pl) says what each step has to give. It runs in SWI-Prolog and gives the
answers of `span.pl` and `closest.pl` on 1,500 random graphs, 522 of them with loops. Eight faults put into it were all
found. The diff rule, shortened:

```prolog
after(C, P)  :- broader(C, P), \+ gone(C, P).        % gone/2 and come/2 are the diff
after(C, P)  :- come(C, P).
kept(C, P)   :- broader(C, P), after(C, P).

affected(D)  :- changed(D).                          % the child of a link on one side only
affected(D)  :- affected(P), kept(D, P).             % and what is below it

old(P, D)    :- part_old(D, P), affected(D).         % below/2 before, for the affected only
old(P, D)    :- part_old(C, P), old(C, D).           % new/2 is the same after

span_after(P, N) :-
    span(P, N0),
    aggregate_all(count, ( old(P, D), \+ old(D, P) ), Less),
    aggregate_all(count, ( new(P, D), \+ new(D, P) ), More),
    N is N0 - Less + More.
```

`old/2` and `new/2` have the shape of `below/2`, which is what the lowering knows already. The rest falls in three kinds:

- **Searches** (`affected/1`, and what is above it): a reachable set from a few starts. This is a new op, for a
  processor or a card.
- **Loops.** Prolog can say what a loop is: categories below each other. The fast way to find them, Tarjan's,
  doesn't follow from that.
  The lowering has to know it as one op, as it knows the sweep.
- **Levels, packed rows, room to spare, batches** aren't in the program, and shouldn't be. They change the time and
  never the answer. They belong in options of the lowering.

What `ways.pl` leaves out: a repeated fact, batches with an order, and a failure on the way.

## 6. A declaration of what runs where

**[John]** The program would also say where each step runs. A sketch, which `ways.pl` reads:

```prolog
place(3, both, [broader/2, after/2]).                % each side keeps a copy
place(3, cpu,  [gone/2, come/2, affected/1, part_old/2, part_new/2, ...]).
place(3, gpu,  [old/2, new/2, span_after/2, closest_after/2, ...]).
```

What has to cross then follows from the clauses: a predicate on one side that reads one that only the other side has. Worked out
from the program, and it is what the built code sends, apart from packing and schedule:

| way | crosses to the card |
|---|---|
| 1 | nothing |
| 2 | the loops, the links between them, and the links |
| 3 | the diff, the affected categories, and the links above them, before and after |
| 4 | the diff |

The answers cross back when somebody asks. So 3 and 4 are one program with two declarations, and so are 1 and 2. That makes the
boundary something to try out, and not something to rewrite for.

[PROLOG_MODEL_TYPES_DATAFLOW_PLACEMENT.md](PROLOG_MODEL_TYPES_DATAFLOW_PLACEMENT.md) has asked for such a planner already, for
tree distance. Its rules would hold here too: placement is chosen per build, a step without an implementation on its side is refused
by name, and nothing moves to the other side silently. This case adds two things: a table that both sides keep, which is
brought up to date by a diff, and a crossing that is derived.

## 7. Working out the change on the card

**[John]** Way 4 would send a few numbers and no lists. The card has the parents in padded rows now, and the third kernel
writes a diff into them. It would need:

1. **The children in padded rows too,** to search downwards. 89 MB at the size of the PC's graph, beside 87 for the parents.
2. **A search,** one launch for each step outwards, until nothing is new. On the stand-in a move takes 1 step down and 28 up
   at the median (141 moves, the largest left out; 31 or fewer up in 90%). In the PC's run an update's writes, up to five
   small launches with their uploads, took 0.6 ms together. At that pace the searches, upwards
   once before and once after, come to some 7 ms. That is an estimate.
3. **Something in place of loops and levels.** Tarjan's algorithm goes one step at a time, which a card is bad at. Going over the
   small graph until no bit changes needs neither. Its cost on long chains is open.

Way 4 would then take the host's 57 ms out. But 3b takes most of them out too, if compiled code does
here what it did for the whole graph: 8.3 s became 2.3 on the PC, one run each. So 4 has to beat 3b and not 3a.

## 8. A suggested order

Each needs John's word.

1. **3b:** the searches and small layouts in C++, beside #4755's. It is the largest part of the time, and has the smallest risk.
2. **The same on the processor alone:** with 3b's code, two small sweeps and a pick for the changed categories only. It is a
   small step from there, and shows what the card adds.
3. **The declaration,** first for the two programs that are built: `place/3` read by the lowering, the crossings derived,
   and a build refused if a step has no implementation on its side.
4. **Way 4,** if steps 1 and 2 leave it room.
5. **Searches as an op of the lowering,** so that `affected/1` is generated and not written.
