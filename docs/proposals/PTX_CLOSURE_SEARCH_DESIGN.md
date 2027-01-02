# Searches from Prolog, on the processor or the card

**Status:** 2 January 2027. Steps 1 and 2 are done, and the pick for some of section 10 is built and hasn't run on a card. Built: the searches, the sweep and the pick for the processor, printed from Prolog, and the declaration
(section 9 has what it does and how fast, in the cloud and on John's PC). The search on the card is a design. **[John]** asked for both parts: the search generated from Prolog, and a
declaration of what runs where. dot reviewed the first draft (1d548559); its points are marked **[dot]**. It goes on from [PTX_CLOSURE_SWEEP_DESIGN.md](PTX_CLOSURE_SWEEP_DESIGN.md) (the sweep and the pick) and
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
  cloud. There #4769 takes 5.3 ms to prepare the sweeps alone. That is a lead and no comparison of whole updates **[dot]**. With more than some 64
  columns it is the slower one, and the sweep stays.

## 2. The program

`broader/2` has the links. `gone/2` and `come/2` are the net change of the *set* of links **[dot]**: a fact that is there twice and loses one
copy is in neither, nor is one that goes and comes again. The edits themselves, with copies and order, are what the
picks and `children/2` go by.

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

[`search.pl`](../../prototypes/closure_search/search.pl) runs it in SWI-Prolog. On 2,000 random updates of small graphs it gives the
counts of `span/2` on the changed links. 712 of the graphs have loops, and 1,072 of the updates change fewer links than they have edits.
[`trial.py`](../../prototypes/closure_search/trial.py) holds a version of section 3 in C++, written by hand, to the counts
that `Live` gives.

It is shorter than #4768's version in two places. Neither changes an answer:

- *`affected/1` goes over the links as they were,* not over those that stay. Take the last link that goes on a path from a seed: its child is a
  seed itself, and the rest of the path stays. So the set is the same, and so it would be over the new links **[dot]**. The search needs only the table that is there.
- *Nothing says what is above the affected.* `old/2` starts at them and only goes up, so it never looks elsewhere.

## 3. The op

A closure is a start and a step over links. The lowering reads these off the two clauses and refuses every other shape by
name, as the sweep's does:

| | starts at | goes over | holds |
|---|---|---|---|
| `affected/1` | `seed/1` | `broader/2`, parent to child | one bit: in the set or not |
| `old/2` | `affected/1` | `broader/2`, child to parent | a bit for each affected category |
| `new/2` | `affected/1` | `after/2`, child to parent | the same |

The two clauses have to match a pattern as a whole, variable for variable **[dot]**. `old(P, D) :- broader(C, P), old(D, D)` or a head `old(P, P)` is
another relation, and a third clause or a condition beside the link isn't this op. `search.pl` has a small version of that check. It
prints this table from the clauses, and refuses five that only look like it.

`ptx_closure_search.pl` has the check that is built. `search.pl` is the trial before it.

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

`old/2` and `new/2` start over the links of each column's category and not at the category. So its own bit comes back only by a path, and a
link from a category to itself counts as one. The set starts at the seeds themselves.

**The count.** `lost/2` has the shape of `span/2`, which the lowering knows: count the bits, without the category's own loop. `\+ old(D, P)` can
only matter when P is affected itself, since D is and D leads to P. So a row that is also a column takes off each D whose row has P's bit. All
other rows are only counted.

## 4. One list of ops, two printers

As now, Prolog exports the start, the links and the ops as a dict, and Python prints them. A simulator runs the same list, and the
tests hold all of them to SWI.

**C++.** One queue, one thread, rows as they are in the tables, with the changed rows' new lists in place of the old, as in
#4769. The printed part is the loop body. The library around it stays by hand, as the launching code is for PTX.

**PTX.** Upwards only, at first. One launch, one thread block for each word of columns, and the block goes on until its own front is
empty. So there is no launch for each step: a median move takes about 28 steps up.

- **A block owns its `seen`, `fresh`, front and list of touched nodes.** No other block reads or writes them **[dot]**.
- *A round:* the threads share out the front and take all its fresh words into an array. Barrier. Then they send: `atom.or` on `seen` gives the old word, so
  exactly one thread finds each bit new. If a thread found any, `atom.or` on `fresh` says whether the node is already on the
  next front, and if not, the thread puts it there. **Barrier again,** before the fronts change places and the counter is cleared **[dot]**. The start
  goes by the same rule.
- *Every thread meets every barrier,* also with nothing to do.
- *A place on the front is claimed within its bound,* before anything is written. Too many nodes or steps sets a mark for the whole block, and then
  nothing that it found is used. Every touched word is cleared afterwards, after a failure too **[dot]**.
- *The count comes after all blocks are done,* since the loop test reads the words of other columns. Nodes touched by two blocks are counted once.
- *No row is long upwards:* the longest has 202 parents. **Downwards it is another matter.** One category has 764,219 children, and a thread that
  takes that row holds up all others. So rows would have to be split. The downward search takes 1 step at the median and can stay on
  the processor, which has that table. The card then doesn't need it.
- *Memory.* `seen` and `fresh` have a word for each category, 42 MB for 64 columns. The fronts, the taken words, the touched list and the two lists of counts
  come on top, and a build has to say how much.
- *One block for 64 columns leaves most of the card idle.* So it may well be slower than the sweep. That has to be measured **[dot]**.

**All or nothing [dot].** The table on the card stays as it is until everything is known. The changed rows lie beside it, and `new/2` reads them from there, as the
processor's search does already. Both searches, the subtraction, the picks and all checks of range and space come first. Then the writes, under the
lock and for one version of the tables. A limit that is reached before that leaves the card as it
was. Any error of a kernel or the driver, before the writes too, makes the card's tables unusable until `rebuild()` loads the host's last version again: a
kernel that went wrong may have written anywhere. No answer comes from half of an update, and none is tried twice.

## 5. What runs where

**[John]** All the splits between processor and card should be declared in Prolog. The program stays one, and a *build* says for each predicate where
it runs and how:

```prolog
run(mostly_gpu, [affected/1],      cpu, [search]).
run(mostly_gpu, [after/2],         gpu, [rows]).
run(mostly_gpu, [old/2, new/2],    gpu, [search(64), sweep]).     % the first that fits the update
run(mostly_gpu, [lost/2, won/2],   gpu, [count]).
run(mostly_gpu, [span_after/2],    gpu, [add, recount]).
kept(mostly_gpu, [broader/2, span/2], cpu, [gpu]).                % owner, and who has a copy
```

Three things follow from it, and nobody writes them down twice:

- *Whether it can be built.* Every predicate has exactly one place and at least one method, and every method has a version for that side and for the shape of the clauses. Whatever a
  clause calls is known. If not, the build is refused by name. A method that is only planned doesn't count as one that is there **[dot]**.
- *What has to cross.* A predicate that one side reads and only the other has, or a small graph that the sweep wants instead.
- *What happens when a method doesn't fit.* The list is in order. What isn't in it doesn't happen, so nothing moves to the
  other side silently. Only a limit that was named in advance leads to the next one. An error of the driver, a lack of memory or a wrong word fails the update **[dot]**.

This is what [PROLOG_MODEL_TYPES_DATAFLOW_PLACEMENT.md](PROLOG_MODEL_TYPES_DATAFLOW_PLACEMENT.md) asked for, for tree distance.

The trial in `search.pl` does this for four builds:

| build | `affected/1` | `old/2`, `new/2` | crosses for an update | missing today |
|---|---|---|---|---|
| `cpu_gpu` | processor, search | card, sweep | two small graphs, before and after; the bits lost and won | nothing: #4769 does this |
| `cpu` | processor, search | processor, search | nothing | the search with columns, the count |
| `mostly_gpu` | processor, search | card, search or sweep | the affected and the diff, or the two small graphs | the search as PTX, adding on the card |
| `gpu` | card, search | card, search or sweep | | **refused:** nobody has planned a set search on the card |

It also refuses seven faulty declarations, such as an empty list, a limit of 0, two places for one predicate, or one that the program doesn't have.

**Built.** [`updates.pl`](../../examples/ptx_category_neighbours/updates.pl) has the program and three builds, and `ptx_update_plan/5` reads them: `cpu`, `cpu_gpu`, and
`cpu_counts`, with the counts on the processor and the picks on the card. Two predicates of the program got lines of their own since the trial: `span/2`, which is the count from scratch, and
`closest/2`, the pick. So far the host owns the tables, and a card that does anything also picks. Another build is refused, and the error says so.

The counts from scratch alone (#4734, #4739, #4752) can get the same kind of lines: `below/2` by `sweep`, its layout by NumPy or C++, and the pick.

**What a build has to say beyond this [dot].** What crosses is who depends on whom, and no schedule. Before the first one is generated, each table and each crossing needs:

| | for example, `cpu_gpu` now |
|---|---|
| who owns it, and who has a copy | the host's tables are the truth |
| which version it belongs to | an update's number, counted up when it has taken |
| its form | rows with room to spare, 32-bit words; the library's ABI number |
| when it goes | at the start, for an update, for an answer, for a recount |
| who says that it arrived | every step on the card is waited for |
| what a failure means | the card's tables are unusable, the host's stay |

A plan now has these as fields, for each table and each crossing: `form`, `version`, `when`, `done` and `fails`. They have one answer each so far. `ptx_search.Plan`
works out again what has to stay and to cross, doesn't run a plan that says anything else, and can't be changed afterwards **[dot]**. An engine is only taken if it was made for the same pick.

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

So 64 is a limit to start with, for this graph and this machine. It belongs to the build and not to the code, and the card needs its own. Above the last limit comes
the recount, also for `cpu`, which would otherwise have no way on past 1,024 columns **[dot]**.

**What this says about the card.** For single moves, one thread in the cloud works out the new counts in 1 to 2 ms. John's card needed
5.6 ms for the two sweeps alone. Those are two machines and two graphs, so this is a hint and no comparison. Its own search may be faster than that, and nobody has timed one. What remains for the card in a single
move is the pick over all categories. That is an argument for declaring the split and measuring, and not for
settling it here.

## 7. What is generated, and what isn't

| | before | now |
|---|---|---|
| which categories a change touches | by hand | from `affected/1` |
| counts before and after, up to the limit | by hand around the sweep | from `old/2`, `new/2`, `lost/2` and `won/2` |
| counts beyond it: links, loops, levels, columns | by hand | by hand, and the sweep over them from `span/2` |
| the sweep and the pick on the processor | NumPy, as a simulation | C++ from the same ops as the PTX |
| what crosses | by hand | from the declaration. The steps themselves by hand |
| rows with room to spare, writes, all or nothing | by hand | by hand |

Generated are the loop bodies, for the processor as for the card. What goes around them is one library by hand, `ptx_search.cpp`. So this isn't yet "everything from Prolog". The last row is upkeep of a table
and no part of the answer.

## 8. Checks that a build needs

- *Everyone agrees:* SWI, the simulator, the printed C++ and the printed PTX in the interpreter, and walks that share no code with them. On random graphs with loops, self-links,
  repeated facts, and edits that undo each other.
- *The rounds [dot]:* different and equal bits that arrive at once, a loop back into the front that is being taken, fronts at their bound and one over, one word and several.
- *The library [dot]:* its own working memory for each engine, lengths and offsets checked, no seeds, repeated ones and too many, failed allocations, and a clean state after
  each. The trial has none of that, apart from the limit.
- *The interpreter* has to learn `atom.or` with a result and a loop whose end depends on the data, with a bound.
- *Faults put in by hand:* either barrier left out, `fresh` not cleared, a node on the front twice or not at all, the loop test left out, a limit that isn't noticed.
- *The same 218 moves as before,* with the same counts and picks asked for, held to the known log. Times from the same start to the same end, with setup, memory and recounts **[dot]**.

## 9. Steps

Each needs John's word.

1. **The search in C++ from Prolog,** with the declaration, in the cloud and without a card. **Built** on John's "Build it".
2. **One run of `cpu` and `cpu_counts` on John's PC,** on the 218 updates that are known there. **Done,** on John's "Run it once" for each.
   `gpu_check_diffs.py run ... --build cpu` does it, under the guards of the runs before. It is held to the known log: each update's moves and number of changed counts, and the hashes of the counts,
   picks and facts at the end. Nine times on the way it works all picks out from a ledger of its own, and up to 40 counts by walks. `cpu` runs with every card hidden from CUDA, and `cpu_counts` may not start a sweep on the card.
3. **The same search as PTX,** with `mostly_gpu`, in the cloud, then one run on the card.
4. **The older ways** under the same declaration.

**What step 1 was held to.** On small random graphs, with loops and repeated facts: the sets of `old/2` and `new/2` themselves, against SWI-Prolog, walks and the ops one by one. Both answers after
2,100 updates by five builds, against walks, and every third by SWI-Prolog's `span_after/2`. The card's part ran in NumPy and as PTX in the interpreter. The library ran under the address,
undefined-behaviour and thread sanitizers, with each allocation failing in turn: afterwards nothing was left in its working memory, and the next answer was right.

**What the library may take [dot].** `HostOps` has a number of threads (at most 8 unless more are asked for) and a number of bytes (1 GiB), for the threads of a sweep together and for the lists of a search. A
sweep takes 68 bytes for a row and thread, about 90 MB a thread on the stand-in. What is over that is refused before it is made, and the update changes nothing. Each `Live` has working memory of its own, held for the
whole of a call, so nobody can close it or look into it meanwhile.

**At full size,** on the stand-in with the same kind of list as in #4769 (200 single moves, 10 of ten, 5 of a hundred, 3 of a thousand), the build `cpu` ended with the counts of the separate program
of #4734 and with the picks of the plain rule. Milliseconds, median, in the cloud with four threads for the sweep and the pick and one for everything else:

| a single move, 200 of them | everything before the writes | the pick |
|---|---|---|
| `[search(64), sweep]` | 4.5 (181 by the search) | 33 |
| `[sweep]` alone | 9.7 | 34 |

These times have the links, the searches, the counts and every check in them, and the picks. Reading the answers isn't in them, nor the start (2 s, with the counts given).

- *The search saves about half* of a single move's work on the counts. The three ways of counting gave the same changes.
- *The pick is now the larger part.* It goes over all 2.6 million categories each time. In #4769's run on John's card it took 5.6 ms. So `cpu_counts` might be the
  quickest split for single moves. The runs on John's PC below show that it is, there.
- *The pick's time moves about* on that machine: 33 ms in this run, and 35 to 97 in others. The counts stay at 4 to 5.
- *A recount takes 5.7 to 6.1 s.* The list needed it for two batches of a hundred.

**On John's PC.** One run of each build at dda26c757, on the real graph (2,624,238 categories, 9,914,840 links), his GTX 1660 SUPER and eight threads, with the 218 updates of #4769's run.
Receipts and logs are in [`build_cpu.jsonl`](../../examples/ptx_category_neighbours/results/build_cpu.jsonl) and
[`build_cpu_counts.jsonl`](../../examples/ptx_category_neighbours/results/build_cpu_counts.jsonl).

- **The answers.** For each update both logs have the same hash of its edits as the known one, and the same number of changed counts. So is the *number* of affected categories, where neither run recounted (all but two
  updates). Which categories those were is in no log **[dot]**. The hashes of all counts, picks and facts at the end are the same.
- **The receipt of `cpu` says `failed`, and stays so.** Its one reason is that a module named `cuda` was loaded, which the script didn't allow. PyTorch imports `cuda.bindings` where it is installed, and this
  package imports PyTorch. No kernel of ours was launched. That explains the verdict, but doesn't prove that the process never touched the card **[dot]**. The script now hides the cards
  from such a build and no longer goes by names of modules. Beforehand the driver itself has to say that it finds no device then; where its Python bindings are missing, only a rehearsal goes on. That keeps
  the devices from the build. It doesn't show that no driver or library was loaded **[dot]**.
- **The receipt of `cpu_counts` says `complete`:** no sweep was launched, 579 picks and 1,704 writes were.

Milliseconds, medians. *Counts* is everything before the writes. Reading all picks back to the host is not in *update*: it took 1.7 (`cpu`) and 2.4 (`cpu_counts`) for a single move.

| moved at once | updates | `cpu`: update | counts | pick | `cpu_counts`: update | counts | pick | `cpu_gpu` (#4769): update | counts | pick |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 200 | 20.2 | 3.6 | 15.8 | **9.6** | 3.6 | 5.3 | 18.5 | 12.4 | 5.6 |
| 10 | 10 | 40.5 | 24.7 | 15.0 | 53.3 | 24.7 | 17.3 | 40.2 | 33.9 | 5.6 |
| 100 | 5 | 299.6 | 284.8 | 14.5 | 313.5 | 289.5 | 21.6 | 359.6 | 352.8 | 5.3 |
| 1,000 | 3 | 327.0 | 311.8 | 15.7 | 417.1 | 361.4 | 46.1 | 394.6 | 384.9 | 5.2 |

- **For a single move `cpu_counts` takes about half the time** of the two others. It was quicker than #4769's run in 187 of 200.
- **Counting on the processor was quicker at every size,** in 215 of the 218 updates of `cpu_counts` and in 216 of `cpu`, against the sweep on the card with its preparation.
- **The card's pick wasn't steady,** and that is much of what made the larger updates slow. Launches of the same kernel over the same number of categories took about 4, 12, 20 or 44 ms, in stretches. The whole of the pick, as in the table, took over 12 ms in 29 of 218 updates:
  the first five, numbers 101 to 107, and every one from 202 on. In #4769's run none took over 6.1. A likely cause is that the card slows its clock when it has nothing to do between picks, where #4769 kept it
  busy with sweeps. The log has no clock speeds, so that is a guess.
- **The larger sizes have few updates,** and two of the hundreds are whole recounts. At 1,000 the counts took longer in `cpu_counts` than in `cpu`, over three updates, and the log doesn't say why.

## 10. A pick only for some

Built on John's "Build it", in the cloud and without a card. After step 2 the pick over all 2.6 million categories was the larger half of a single move. But few of them can get another one.

```prolog
offer(P, N)       :- children(P, W),       W >= 2, W =< 32, span(P, N).          % what closest/2 sees of a parent
offer_after(P, N) :- children_after(P, W), W >= 2, W =< 32, span_after(P, N).
other_offer(P) :- offer(P, N), \+ offer_after(P, N).
other_offer(P) :- offer_after(P, N), \+ offer(P, N).

again(X) :- removed(X, _).
again(X) :- added(X, _).
again(X) :- after(X, P), other_offer(P).
```

`removed/2` and `added/2` are the edits themselves, each copy, since `children/2` counts those and a tie goes by their order. `children_after/2` adds them up as `span_after/2` does.

**Why nobody else's pick changes.** `closest/2` goes over the links of X in their order and keeps the smallest offer, the first of equals. Who isn't in `again/1` has the same links in the same order, and each of
their parents makes the same offer, or none as before. So every step of the pick is the same. This doesn't ask how the counts came about. It needs `offer/2` to be just what the pick does with a parent: the
lowering holds its body to the pick's own goals behind the link, one for one, and refuses anything else by name.

**The filter does most of it.** A parent with over 32 children makes no offer before or after, whatever its count does, and those have the most children. By "another count or number of children" alone a single move
on the stand-in reaches 79,000 categories at the median of 60. By offers it is 5,770 at the median of 40, and 44,184 at most.

**What is declared.** A pick has one more method, and the builds `cpu_again` and `gpu_again` have it beside `cpu` and `cpu_counts`:

```prolog
run(gpu_again, [children_after/2], cpu, [add]).
run(gpu_again, [other_offer/1],    cpu, [compare]).
run(gpu_again, [again/1],          cpu, [rows]).
run(gpu_again, [closest/2],        gpu, [only(again/1, 65536), pick]).     % over 65,536 of them everybody picks
kept(gpu_again, [closest/2], gpu, []).
```

The last line is new in kind. Until now every pick was made for every update, and none had to stay. Here those of the others do, so the plan has to say where. Nobody has a copy, and after any failure all
are made anew. So they are at the start, and when a row finds no room and the tables are made anew.

**What is generated.** The comparison of the offers is the pick's own loop body, run on one parent with the numbers before and after. Two ops of the searches collect who picks again, over the links after. The pick for
some is the loop body of the pick once more, on both sides: in C++ over a list of nodes, and as a kernel whose thread *i* answers for the *i*-th node of a list.

**An old answer looks like a new one.** A thread that wrote nothing, or wrote elsewhere, would leave it standing, and no later look could tell. So on a card the places of the new answers are marked first. Afterwards a
kernel of its own collects what is in just those places **[dot]**, into words that are marked too. A mark that is left fails the update before the host has taken it. That makes three launches, of the writing kernel, the pick and the
reading one. An answer that is wrong but is a category isn't noticed by this, as it isn't for a pick of everybody. Only a build that picks for some has these kernels, so the others compile what they did.

**What it was held to.** `again/1` itself against SWI-Prolog, after 480 updates of small graphs, a quarter of them with a parent at 1 to 3 or 31 to 33 children. After every update all picks against those of an engine
started anew on the facts after, for both builds. 13 changes by name **[dot]**: ties that a count breaks or an order, 2 and 32 children crossed each way, a parent with another count and as many children, one
copy of a link of two. Nobody, as many as the limit, and one more: each with just the launches that it should take. Each call of the driver failing in turn. Faults put in by hand, such as no comparison of the offers, a kernel that
skips its last node, or one that writes nowhere or in the next place: each is noticed in that update, and `rebuild()` makes it good.

**At full size,** on the stand-in, by the list of step 2. One observed run of each build in the cloud **[dot]**, on four threads, one right after the other. That machine was slower then than for the table in section 9.
Milliseconds, medians:

| moved at once | updates | picking again, of 2,626,599 | `cpu`: update | its pick | `cpu_again`: update | finding them | their pick |
|---|---|---|---|---|---|---|---|
| 1 | 200 | 6,457 | 125.9 | 116.3 | 9.8 | 1.2 | 1.3 |
| 10 | 10 | 70,066 | 191.4 | 108.5 | 105.1 | 11.6 | 7.5 |
| 100 | 5 | 248,535 | 3,637.9 | 107.0 | 3,280.7 | 39.1 | 24.7 |
| 1,000 | 3 | everybody | 1,172.3 | 113.6 | 1,302.8 | 39.3 | 156.9 |

- *The answers are the same:* over all 218 updates both builds had the same number of changed counts at each, and the same counts and picks at the end. So had `gpu_again` with NumPy in the card's place, after 18.
- *Finding them costs as much as their pick,* and more for batches. Their rows lie all over the table. On a card the pick for everybody took 4 ms, so its limit has to be lower than the processor's. 262,144 and 65,536 are
  guesses to start with, and only a run on John's PC can say.
- *For a thousand moves* everybody picks, and the time that it took to find out is lost.
- *This is no general speed,* and no result for a card: nothing says yet how fast `gpu_again` is, nor whether the card's pick for some is quicker than the processor's.

`gpu_check_diffs.py run ... --build cpu_again|gpu_again` runs both on the PC, under the guards of step 2 and held to the same log. It hasn't run there.

## 11. Open

- The host keeps its own counts now. In `mostly_gpu` it would have to read the changed ones back, or stop keeping them.
- For 65 to some thousand columns both ways are middling. Passing bits on in a better order would save visits, which are 4 to 5 for each row there.
