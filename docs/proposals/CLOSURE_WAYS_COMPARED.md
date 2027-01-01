# Counting descendants: the ways compared, and where each step runs

**Status:** a comparison of what was built up to 1 January 2027, and a sketch of what could come next. Nothing
in sections 5 to 7 is built, beyond a small Prolog program that runs. **[John]** asked for the comparison, and
the ideas marked with the name are John's. dot's review of the first draft is folded in and marked **[dot]**.

The question is the same each time: for every category of English Wikipedia, how many distinct categories lie
below it, and which parent is the closest by that count. The graph has 2,624,238 categories, 9,914,840 links
and 323 loops. Two Prolog programs state it, [`span.pl`](../../examples/ptx_category_neighbours/span.pl) and
[`closest.pl`](../../examples/ptx_category_neighbours/closest.pl), and SWI-Prolog runs them as they stand.

## 1. In short

- **From scratch, the processor and the card are of comparable speed:** 4.8 s for the counts alone, the median of five, and
  4.1 s for counts and picks, one run. Preparing the graph is most of it on both.
- **By diffs, one moved category takes 92 ms** on the card at the median, in place of a fresh start, **and 18.5 ms when the
  host's part is compiled.** The slowest of 200 made-up moves took 3.5 s, and 1.0 s compiled.
- **How much of that gain is the diff rule's and how much the card's, nobody has measured.** The rule works on a
  processor too, which isn't built. It is the missing row of the table, and it may be as fast for single moves.
- **Of the three, only the two kernels come from Prolog.** The processor's program and all preparation are by hand.
- **All the ways can be said in Prolog,** the diff rule included, in a program that runs. What is missing is a
  lowering for it, and a declaration of what runs where.

## 2. The ways

| | what it does | prepares the graph | state |
|---|---|---|---|
| **1** | the processor alone: short lists for small categories, rows of bits for the others | C++ | merged, #4734 |
| **2** | the card counts from scratch, over links packed without gaps | NumPy, or C++ | merged, #4739 and #4752, and #4755 for the C++ |
| **3a** | the card keeps the parents in rows with room to spare **[John]**; the host works out what changed | NumPy | merged, #4766 |
| **3b** | the same, with that step compiled | C++ | run once, draft #4769 |
| **4** | only the diff goes to the card, which works out the rest **[John]** | the card | not built |

1 and 2 are one algorithm in two places: collapse the loops, go up the levels, OR the children's rows, count the
bits. Way 1 has one addition, the short lists. 3a and everything after it is another algorithm, which
changes finished counts. It starts over only when a change reaches too far ([its design](PTX_SWEEP_DIFFS_DESIGN.md)).

## 3. What was measured

All on John's PC (i7-10700KF, GTX 1660 SUPER), from links in memory. Every answer that a way gives was right. For 3a and 3b
on the full graph that was checked once each, after the last of the same 218 updates **[dot]**.

| way | time | of that, preparing | how often measured |
|---|---|---|---|
| 1, 8 threads, counts only | 4.8 s | 3.1 s | median of five |
| 2, NumPy, counts and picks; the clock stops at the picks, before the counts are read back | 11.44 s | 8.3 s | one run |
| 2, C++, counts and picks, both read back | 4.14 s | 2.3 s | one run, in #4755 |
| 3a, one link moved, made up | 92 ms, 90% within 128, slowest 3.5 s | 57 ms | 200 moves in one run |
| 3a, 1,000 small ones at once | 1.3 s | 1.0 s | 3 batches in the same run |
| 3b, the same moves as 3a, one at a time | 18.5 ms, 90% within 25, slowest 1.0 s | 5 ms | 200 moves in one run |
| 3b, the same batches of 1,000 | 0.39 s | 0.19 s | 3 batches in the same run |

The rows are not benchmarks of each other. "Preparing" is loops and rows in 1, the same and the pick's links in 2,
and the searches with their two small layouts in 3a and 3b. To start from nothing, 3a also needs 12.8 s once, and 3b 8.8 s.

**3a and 3b can be compared,** as they did the same moves with the same kernels. From 92 to 18.5 ms is what was observed. The host's part,
which the C++ replaces, went from 57 to 5 ms. The card's own steps were quicker in 3b's run too, and why isn't
known, so how much of the whole difference is the C++'s can't be said **[dot]** ([details](PTX_SWEEP_DIFFS_DESIGN.md), section 9).

**What the table can't show.** From 2 to 3a two things changed at once: the rule, and where the tables live. For a
single move the card does little: two sweeps over some 3,800 rows each, and a pick for all categories.

| a single move, ms at the median | the card, measured on the PC | a processor, measured in the cloud |
|---|---|---|
| the two sweeps | 13 in 3a's run, 6 in 3b's | 4 to 8, in NumPy |
| the pick, all categories | 22 in 3a's run, in stretches of 4 to 43; 6 in 3b's | 60, compiled, 4 threads; 160 to 185 with one |
| the pick, only where a choice can change | not built | 1, compiled, 1 thread; 90% within 6, slowest 13 |

The cloud machine has four cores at 2.1 GHz, and its graph is a stand-in of the same size. So the last column says
only that a processor isn't out of the running. Its last row is for 60 moves, from a finished list: 3,850 categories
at the median, 62,925 at most. Making that list isn't in the time. The same could be done on the card. The
numbers are from [`pick_lists.py` and `picks.cpp`](../../prototypes/closure_ways/).

**So where does the card earn its place?** Not clearly in single moves, by these numbers. It could in many changes
at once, in questions over all categories after each change, and where other work on the card needs the counts there.
What settles it is the same list of moves on a processor, with the same counts and picks asked for **[dot]**. 3b
has the larger part of what that needs. With 3b the card's two steps are over half of a single move's time, so the question weighs more than it did.

## 4. What comes from Prolog today

| | stated in Prolog | generated from it | by hand |
|---|---|---|---|
| the answer, all ways | `span/2`, `closest/2` | | |
| way 1 | | nothing | all of it |
| way 2 | | the sweep and the pick, as PTX | loops, levels, rows, uploads, order of the launches |
| ways 3a and 3b | | the same two; the pick has a test for gaps more | the searches, the small layouts, the writing kernel, the padded rows, all or nothing |

The program is the reference in every test. But for way 1, and for the host's part of the others, it checks the code and
doesn't make it.

## 5. All of it in Prolog

[`ways.pl`](../../prototypes/closure_ways/ways.pl) says what each step has to give. It runs in SWI-Prolog and gives the
answers of `span.pl` and `closest.pl` on 1,500 random graphs, 522 of them with loops, for the sweep and for the
diffs. Nine faults put into it were all found. The diff rule, shortened:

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

The loop test `\+ old(D, P)` needs no others than the affected. If P is below D by a path with a changed link, P is
below the last one's child, and so affected. If the path has none, P is below D in `kept/2`, and affected as D is.

`old/2` and `new/2` have the shape of `below/2`, which is what the lowering knows already. The rest falls in three kinds:

- **Searches** (`affected/1`, and what is above it): a reachable set from a few starts. This is a new op, for a
  processor or a card.
- **Loops.** Prolog can say what a loop is: categories below each other. The fast way to find them, Tarjan's,
  doesn't follow from that.
  The lowering has to know it as one op, as it knows the sweep.
- **Levels, packed rows, room to spare, batches** aren't in the program, and shouldn't be. They change the time and
  never the answer. They belong in options of the lowering.

What `ways.pl` leaves out: a repeated fact, the order of batches, and all or nothing when one fails. Here facts are a set,
and new ones come last.

## 6. A declaration of what runs where

**[John]** The program would also say where each step runs. A sketch, which `ways.pl` reads:

```prolog
place(3, both, [broader/2, after/2]).                % each side keeps a copy
place(3, cpu,  [gone/2, come/2, affected/1, part_old/2, part_new/2, ...]).
place(3, gpu,  [old/2, new/2, span_after/2, closest_after/2, ...]).
```

What has to cross then follows from the clauses: a predicate on one side that reads one that only the other side has. Worked out
from the program, this is the graph that an update or a run needs on the card. The built code sends the same, packed:

| way | crosses to the card |
|---|---|
| 1 | nothing |
| 2 | the loops, the links between them, and the links |
| 3 | the diff, the affected categories, and the links above them, before and after |
| 4 | the diff |

So 3 and 4 are one program with two declarations, and so are 1 and 2. That makes the boundary something to try out, and
not something to rewrite for.

**It is a list of who depends on whom, and no plan of transfers yet [dot].** `ways.pl` stops at a call that it doesn't
know or that has no place, and a lowering would have to as well. A plan has to say more:

- *For each crossing:* its mode, that it is a finished table, and its form in memory.
- *When:* the tables that go up once at the start, the diff of each update, the word back that it is done or failed,
  the answers when somebody asks, and the whole recount when a change reaches too far. "Only the diff" is the
  graph's part of an update that goes well, and not all traffic.
- *`both`* is a promise and not two copies: one side owns the table, each version has a number, and an update takes on
  both sides or on neither. Way 3a has that by hand.
- *`span/2` in ways 3 and 4* is what the last update left. It is state, kept and not worked out again.

[PROLOG_MODEL_TYPES_DATAFLOW_PLACEMENT.md](PROLOG_MODEL_TYPES_DATAFLOW_PLACEMENT.md) has asked for such a planner already, for
tree distance. Its rules would hold here too: placement is chosen per build, a step without an implementation on its side is refused
by name, and nothing moves to the other side silently. This case adds two things: a table that both sides keep, which is
brought up to date by a diff, and a crossing that is derived.

## 7. Working out the change on the card

**[John]** Way 4 would send a few numbers and no lists. The card has the parents in padded rows now, and the third kernel
writes a diff into them. It would need:

1. **The children in padded rows too,** to search downwards. 89 MB at the size of the PC's graph, beside 87 for the parents.
2. **A search,** one launch for each step outwards, until nothing is new. On the stand-in a move takes 1 step down and 28 up
   at the median (141 moves, the largest left out; 31 or fewer up in 90%), and up twice, before and after. What a step costs
   has to be measured. A small launch with its upload took about 0.1 ms in the PC's run, but that one only writes.
3. **Something in place of loops and levels.** Tarjan's algorithm goes one step at a time, which a card is bad at. Going over the
   small graph until no bit changes needs neither. But a category's own loop must still be left out, so it takes more than
   reaching upwards and counting: it has to know who reaches back **[dot]**.
4. **Bounds** on the memory for a search, on its steps, and a way out to the whole recount **[dot]**.

Way 4 would take the host's part out and put its own searches in. That part is 5 ms for a single move in 3b, not 3a's 57. At
the median it would have to do some 57 steps of searching, and the layouts, in less than that. So for single moves it has little to win, and
for batches more: 0.19 s of host work for 1,000 moves. This is arithmetic, and nobody has timed a step.

## 8. A suggested order

Each needs John's word.

1. *Done, in draft #4769:* **3b,** the searches and small layouts in C++, beside #4755's, and nothing else changed.
2. **The same on the processor alone,** on the same moves and with the same answers asked for. That shows what the card adds.
   Picking only where a choice can change is a step of its own, for both.
3. **The declaration,** once both work: `place/3` read by the lowering, for the two programs that are built, with section 6's
   list. A build is refused if a step has no implementation on its side.
4. **Way 4,** if steps 1 and 2 leave it room.
5. **Searches as an op of the lowering,** so that `affected/1` is generated and not written.
