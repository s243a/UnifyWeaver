# Searches from Prolog, on the processor or the card

**Status:** a design, 1 January 2027. Nothing here is built, beyond a Prolog trial that runs and a C++ trial that was
timed. **[John]** asked for both parts: the search generated from Prolog, and a declaration of what runs where. It
goes on from [PTX_CLOSURE_SWEEP_DESIGN.md](PTX_CLOSURE_SWEEP_DESIGN.md) (the sweep and the pick) and
[PTX_SWEEP_DIFFS_DESIGN.md](PTX_SWEEP_DIFFS_DESIGN.md) (updates by diffs).

When links change, the card sweeps a small graph and picks again, and both kernels come from Prolog. The step before that is
written by hand: C++ finds which categories a change can touch, takes their links out of the tables, and finds the loops and
levels among them (#4769). It runs on the processor only.

## 1. In short

- **An update is three closures and a count,** in a Prolog program that runs (section 2).
- **One op does all three,** a search that carries a bit for each column. It is read off two clauses, as the sweep is.
- **It needs no loops, levels or small graph.** So the part that is hardest to generate goes away, for updates with few columns.
- **It can be printed as C++ and as PTX** from the same list of ops. A declaration says which, for each predicate **[John]**.
- **The trial is fast on a processor:** 1.8 ms for the whole change of the counts at the median of 146 single moves, on one thread in the
  cloud. There #4769 takes 5.3 ms to prepare the sweeps alone. With more than some 64 columns it is the slower one, and the sweep stays.

## 2. The program

`broader/2` has the links, `gone/2` and `come/2` what changes.

```prolog
after(C, P) :- broader(C, P), \+ gone(C, P).
after(C, P) :- come(C, P).
seed(C) :- gone(C, _).
seed(C) :- come(C, _).

:- table affected/1.                                 % whose place in somebody's count can change
affected(D) :- seed(D).
affected(D) :- affected(P), broader(D, P).

:- table old/2, new/2.                               % below/2 for those only, before and after
old(P, D) :- broader(D, P), affected(D).
old(P, D) :- broader(C, P), old(C, D).
new(P, D) :- after(D, P), affected(D).
new(P, D) :- after(C, P), new(C, D).

lost(P, N) :- aggregate_all(count, ( old(P, D), \+ old(D, P) ), N).
won(P, N)  :- aggregate_all(count, ( new(P, D), \+ new(D, P) ), N).
span_after(P, N) :- span(P, N0), lost(P, L), won(P, W), N is N0 - L + W.
```

[`search.pl`](../../prototypes/closure_search/search.pl) runs it in SWI-Prolog. On 2,000 random updates of small graphs, 699 with
loops, it gives the counts of `span/2` on the changed links. [`trial.py`](../../prototypes/closure_search/trial.py) holds a
version of section 3 in C++, written by hand, to the counts that `Live` gives.

It is shorter than #4768's version in two places. Neither changes an answer:

- *`affected/1` goes over the links as they were,* not over those that stay. A link that goes is in `gone/2`, so its child is a seed already.
  So the search needs only the table that is there.
- *Nothing says what is above the affected.* `old/2` starts at them and only goes up, so it never looks elsewhere.

## 3. The op

A closure is a start and a step over links. The lowering reads these off the two clauses and refuses every other shape by
name, as the sweep's does:

| | starts at | goes over | holds |
|---|---|---|---|
| `affected/1` | `seed/1` | `broader/2`, parent to child | one bit: in the set or not |
| `old/2` | `affected/1` | `broader/2`, child to parent | a bit for each affected category |
| `new/2` | `affected/1` | `after/2`, child to parent | the same |

`search.pl` has a small version of that check, and prints this table from the clauses.

Each node has two words, or a few, with a bit for each column: `seen`, and `fresh` for what hasn't been passed on yet.

```
start   for column j, category D:   send bit j over D's links         (a set: give D itself its bit)
step    for each node x of the front:  v = fresh[x];  fresh[x] = 0    [take, v]
        for each link x -> p:          f = v and not seen[p]          [send, v]
                                       seen[p] |= f;  fresh[p] |= f;  p joins the next front if f isn't 0
until the front is empty
```

**Why it is right.** Each bit is sent over each link of a node once, when it is fresh there. At the end every node has what its
neighbours have, which is what the clauses say, and nothing else, since a bit only moves along links. It ends, as `seen` only grows. This is
what tabling does with the same clauses, a batch at a time.

**Loops and levels don't come into it.** The sweep visits a row once, so it must know the order, and collapse loops to have one. Here a node comes
back when something new arrives. That costs repeated visits and saves Tarjan's algorithm, the levels, the new numbers and the
upload. With one column nothing can come back, so then it costs nothing.

**The count.** `lost/2` has the shape of `span/2`, which the lowering knows: count the bits, without the category's own loop. `\+ old(D, P)` can
only matter when P is affected itself. So a row that is also a column takes off each D whose row has P's bit. All
other rows are only counted.

## 4. One list of ops, two printers

As now, Prolog exports the start, the links and the ops as a dict, and Python prints them. A simulator runs the same list, and the
tests hold all of them to SWI.

**C++.** One queue, one thread, rows as they are in the tables, with the changed rows' new lists in place of the old, as in
#4769. The printed part is the loop body. The library around it stays by hand, as the launching code is for PTX.

**PTX.** Upwards only, at first. One launch, one thread block for each word of columns, and the block goes on until its own front is
empty. So there is no launch for each step: a median move takes about 28 steps up.

- The threads share out the front. They first take all fresh words into an array beside the front, then meet at a barrier, and
  then send. Otherwise a bit that arrives while its node is being taken could be lost.
- `atom.or` on `seen` gives the old word, so exactly one thread finds each bit new. `atom.or` on `fresh` does the same for
  who puts the node on the next front.
- No row is long: the longest has 202 parents. **Downwards it is another matter.** One category has 764,219 children, and a thread that
  takes that row holds up all others. So rows would have to be split. The downward search takes 1 step at the median and can stay on
  the processor, which has that table. The card then doesn't need it.
- A block has a limit for its front and its steps. Over that, it stops and says so, and the update goes the other way (section 6).
- `seen` and `fresh` have a word for each category, 42 MB for 64 columns. A list of the nodes that were touched clears them.

**All or nothing.** `old/2` is searched first, then the links are written, then `new/2`. The counts are added last, from two
lists that were kept apart. If anything fails before that, the same third kernel writes the old links back. After
that, the card's tables are as unusable as they are now after a failed write, and `rebuild()` is the way out.

## 5. What runs where

**[John]** All the splits between processor and card should be declared in Prolog. The program stays one, and a *build* says for each predicate where
it runs and how:

```prolog
run(mostly_gpu, [affected/1],      cpu, [search]).
run(mostly_gpu, [after/2],         gpu, [rows]).
run(mostly_gpu, [old/2, new/2],    gpu, [search(64), sweep]).     % the first that fits the update
run(mostly_gpu, [lost/2, won/2],   gpu, [count]).
kept(mostly_gpu, [broader/2],      [cpu, gpu]).                   % tables that stay between updates
```

Three things follow from it, and nobody writes them down twice:

- *Whether it can be built.* Every predicate has exactly one place. Every method has a version for that side and for the shape of the clauses.
  If not, the build is refused, and the error names the predicate, the method and the side.
- *What has to cross.* A predicate that one side reads and only the other has.
- *What happens when a method doesn't fit.* The list is in order. What isn't in it doesn't happen, so nothing moves to the
  other side silently, as [PROLOG_MODEL_TYPES_DATAFLOW_PLACEMENT.md](PROLOG_MODEL_TYPES_DATAFLOW_PLACEMENT.md) asks.

`search.pl` does this for four builds:

| build | `affected/1` | `old/2`, `new/2` | crosses for an update | |
|---|---|---|---|---|
| `cpu` | processor, search | processor, search | nothing | new |
| `cpu_gpu` | processor, search | card, sweep | the affected, the links after | what #4769 does |
| `mostly_gpu` | processor, search | card, search or sweep | the affected, the diff | new |
| `gpu` | card, search | card, search or sweep | | **refused:** no search for a set on the card |

The pick isn't among these lines yet. With the pick on the card, `cpu` would send it the changed counts and links.

The counts from scratch (#4734, #4739, #4752) get the same kind of lines: `below/2` by `sweep`, its layout by NumPy or C++, and the pick.

**What the lines don't say yet:** the form in which something crosses, when, and which side owns a table that both keep. The code does this by hand
now: the host's tables are the truth, and the card's are written first. The declaration would have to name the owner before another
order can be built.

## 6. Which method for which update

The number of columns decides, and it is known before anything is sent to the card.

| columns | updates | the search, whole change of the counts | #4769's host part, without the sweeps | visits for each row |
|---|---|---|---|---|
| 1 | 77 single moves | 1.2 | 3.9 | 1.0 |
| 2 to 64 | 61 single moves | 4.2 | 8.6 | 1.6 |
| 65 to 256 | 6 single moves | 81 | 46 | 4.2 |
| 257 to 1,024 | 2 single moves | 637 | 85 | 4.9 |
| 1 to 64 | 6 batches of ten | 26 | 29 | 3.3 |
| 65 to 256 | 6 batches of ten | 99 | 47 | 4.1 |

These are made-up moves on the stand-in of full size, one thread in the cloud, in ms at the median of one timing each. Four of 150 single moves are left
out, with over 1,024 columns or too much work. What is above 64 columns rests on a few updates. The search was right on all 158 updates, against the
counts that #4769's code gives. In its run on John's card, 181 of 197 single moves had at most 64 columns, but only 3 of 10 batches of ten, and no larger batch.

So `[search(64), sweep]` is a sensible first list. The limit belongs to the build and not to the code, and the card needs its own.

**What this says about the card.** For single moves, one thread in the cloud works out the new counts in 1 to 2 ms. John's card needed
5.6 ms for the two sweeps alone. Those are two machines and two graphs, so this is a hint and no comparison. Its own search may be faster than that, and nobody has timed one. What remains for the card in a single
move is the pick over all categories. That is an argument for declaring the split and measuring, and not for
settling it here.

## 7. What is generated then, and what isn't

| | now | with this design |
|---|---|---|
| which categories a change touches | by hand | from `affected/1` |
| their links, loops, levels, columns | by hand | not needed up to 64 columns; by hand beyond |
| counts before and after | from Prolog (the sweep) | from Prolog |
| the pick | from Prolog | from Prolog |
| what crosses, and when | by hand | what: from the build. When: by hand |
| rows with room to spare, writes, all or nothing | by hand | by hand |

So this isn't yet "everything from Prolog". The last row is upkeep of a table and no part of the answer.

## 8. Checks that a build needs

- SWI, the simulator, the printed C++ and the printed PTX in the interpreter agree on random graphs, with loops, repeats and self-links, for both widths.
- The interpreter has to learn `atom.or` with a result and a loop whose end depends on the data, with a bound.
- Faults put in by hand: a barrier left out, `fresh` not cleared, a node put on the front twice or not at all, the loop test left out, a limit that isn't noticed.
- The same 218 moves as before, held to the known log.

## 9. Steps

Each needs John's word.

1. **The search in C++ from Prolog,** with the declaration for `cpu` and `cpu_gpu`, in the cloud. This replaces the hand-written downward search and gives
   the processor's own update, which #4768 says is the missing comparison.
2. **The same search as PTX,** with `mostly_gpu`, in the cloud, then one run on the card.
3. **The older ways** under the same declaration.

## 10. Open

- Is the order *old, write, new* safe enough, or should the card keep the changed rows beside the table until the end?
- The host keeps its own counts now. In `mostly_gpu` it would have to read the changed ones back, or stop keeping them.
- For 65 to some thousand columns both ways are middling. Passing bits on in a better order would save visits, which are 4 to 5 for each row there.
