# Keeping the counts and picks right while links change

**Status:** built, and right in its two runs on John's card on 1 January 2027, 218 updates of the full graph each:
92 ms for a median move of one category with NumPy on the host (section 8), 18.5 ms with C++ there (section 9). dot reviewed the first draft (434836a5) and
cleared the argument and the direction; its conditions are folded in and marked **[dot]**. It builds on [PTX_CLOSURE_SWEEP_DESIGN.md](PTX_CLOSURE_SWEEP_DESIGN.md), the sweep and the pick.

The idea is John's (1 January 2027): keep the kernel, and bring the graph up to date with diffs
instead of preparing it again, for "essentially a realtime workflow". So is the padded table of
section 4. The whole job takes 11.4 s on his card, and 8.3 s of that prepares the graph.

## 1. In short

- **The kernels are loaded once.** They don't depend on the graph, which is an input. The run
  on small graphs and the one on all of Wikipedia used the same two.
- **A changed link changes little.** Only what is below it can be newly counted or no longer,
  and only for what is above it. So sweep those columns on that small part of the graph, as it
  was and as it is, and add the difference to the counts. The sweep kernel does it as it
  stands, on a small input.
- **The parents stay on the card,** in rows with room to spare. An edit writes a few numbers,
  and every category's closest parent is picked again. That took 6 ms with rows without gaps, and 5
  to 46 ms with them in the first run, 5 to 6 ms in the second. Why it varies is open (section 9).
- **On a full-size stand-in,** moving one category touches 1 column and 8,500 rows at the
  median, out of 2.6 million columns and 1.26 million rows. NumPy needs 38 ms to work out which.

## 2. What the program says

The Prolog programs stay as they are. `broader/2` changes as `retract/1` and `assertz/1` would
change it: facts go, the first match first, and new ones come at the end. After each update the
answers are those of `span/2` and `closest/2` on the facts as they then are, ties included.

The lowering goes on refusing a table declared `dynamic` or `incremental`. What changes is an
input of the host, not the program: `update(add, remove)`, with two lists of facts.

A diff of two dumps has no order of its own. New facts then come in the order of the newer file.
A tie can fall differently than in a fresh run on that file, and nothing else can.

Updates are numbered and go in one order, each onto the state that the one before left **[dot]**.
A category's number is never given to another. The first version takes links between categories
that are there already; new and deleted categories are a step of their own **[dot]**.

## 3. The counts

Write G for the links before, H for those after, and K for the links in both. A *changed* link is
in one of G and H only. A second copy of a fact, or one copy fewer, changes `children/2` and the
order, but is no changed link.

**The columns that can change** are `A`: the child of each changed link, and all that is below it
over links of K.

*Why.* Take a pair P, D that is counted on one side only.

- *P reaches D on one side only.* Its path there uses a changed link. After the last one the path
  lies in K. So D is that link's child, or below it in K, and is in `A`.
- *P reaches D on both, and D reaches P on one side only,* so the loop test `\+ below(D, P)`
  changes. The path from D to P has a last changed link too, and its child C reaches P over K.
  P reaches D on that side, so C does as well, by way of P. If that path uses a changed link, the
  first case applies to it. If not, D is below C in K. Either way D is in `A`.

**The update**

```
A     = the children of changed links and what is below them in K        one search down
for G, then H:
    V = A and all that is above it                                      one search up
    sweep V's links, with columns for A only                            the merged kernel
counts[P] += (bits of P in H) - (bits of P in G)
```

- *Other columns cancel,* so they are left out. A column that didn't change after all adds 0.
- *Loops need no upkeep.* V holds everything above its members. So it holds every loop that any
  of them is on, whole. The layout of the small graph finds the loops and levels again, and a
  link that closes or opens one is like any other.
- *The layout* has one addition, a list of wanted columns. It is part of `Layout`, which keeps the
  number of nodes and that of columns apart **[dot]**. With all columns wanted, the layout is
  the one it was.
- *Counts are kept for each category,* not for each row of a layout: 10.5 MB. Rows belong to one
  layout, and each small graph has its own. The pick's `row_of` is then the category's own number.

## 4. The picks

**[John]** The links are a sparse matrix already, in compressed rows: one array of parents and one
that says where each row starts. The values would all be 1, so only the positions are kept. But
in that form a new link moves everything after it. With room to spare in each row, it doesn't.

The card only needs the lists of parents, and they are short. On the stand-in the median is 3, 99%
have at most 11, and the longest has 29.

| room in each row | size on the stand-in | |
|---|---|---|
| none, as now | 40 MB | a new link moves the rest |
| for the longest list | 305 MB | one odd category sets the size for all |
| **8, and a longer row at the end for the 4.6% with more** | about 100 MB | proposed |

- *A link that goes* leaves a gap, a number that is no category's. The rest stay where they are, so
  their order stays, and the order decides ties. The pick skips a gap. That is one new test in the
  kernel, and a row's end comes from its room, not from the next row's start.
- *A link that comes* goes behind the last. In a full row the gaps are closed first. If there are
  none, the row moves to the end, with twice the room. When the end is used up, the table is made
  anew.
- *All categories are picked again.* That is simpler than working out whose parents changed, and
  the card did it in 6 ms, without gaps. A list of them comes only if the new time asks for it, and it
  doesn't yet: the host takes longer (section 8)
  **[dot]**. Such a list is long too: 7,000 categories at the median for one move, 78,000 for ten.
- *Writing the changes* is a third kernel: `table[index[i]] = value[i]`, each index once. It
  serves the parents, the numbers of children and the counts.
- *The host* has the same rows, and the links downwards in rows of the same kind. Both copies get the
  same writes, so they can be compared word for word.

The sweep gets its small graph packed and without gaps, since a new one is made each time. At 8,500
rows that is some 100 KB.

## 5. What it costs

These are the model's numbers, from before anything ran on a card. Those of what was built are in
section 7, and the card's in section 8.

The stand-in has 2,626,599 categories and 9,914,482 links, no loops and 46 levels. An edit takes a
link at random and gives its child the parent of another link. "Host" is NumPy on one thread of a
cloud machine, finding A and V and preparing both small graphs. It includes work on the picks that
section 4 does away with. The kernels ran as a simulator, so they have no time of their own here.

| moved at once | columns | rows | host, ms |
|---|---|---|---|
| 1, median | 1 | 8,546 | 38 |
| 1, 90% within | 41 | 33,559 | 142 |
| 1, 99% within | 8,491 | 227,062 | 1,591 |
| 10, median | 70 | 40,992 | 223 |
| 100, median | 1,142 | 112,678 | 849 |
| 1,000, median | 12,597 | 269,702 | 2,719 |

The last three rows move only categories with at most 512 below them, 97% of the links. Of 300 single
moves, 2 had over 60,000 columns and were left out.

- **On the card** a launch has room for 16,384 columns, so all medians above take one launch before
  and one after. For scale: the whole English slice, 6,877 rows, took 0.27 ms for all its columns,
  and a launch over all of Wikipedia takes 7 ms. So the host sets the time, and the pick is next.
- **For a single edit the card isn't needed for the count.** One column over some thousand rows is
  quick on the processor too. The card earns its place in the pick over all categories, and when many
  edits come together, which share rows and a launch.
- **Expected for one move:** under 100 ms at the median with NumPy, if moves are like these. That is an
  estimate. Compiled code for the two searches and the small layout, as #4755 has for the whole
  graph, should help most.
- **Many edits** are better taken together, until a whole recount is cheaper.

**When a recount is due [dot].** Columns alone don't say it: one column can have a wide graph above it.
So `Work` adds up every link and node that the searches look at, on both sides, and a fixed amount for
each launch. Past half of what the whole graph would come to, the searches stop, before the next
step's links are gathered. The update then sweeps the whole graph as it will be, and goes on like any
other. Half was a guess, and section 8 has what the card says to it. The sweep takes fewer columns at a time when the
card's memory is short, and says so before its first launch if not one slice fits.

**Wikipedia itself differs.** Its categories have 4,698 others above them on average, against 3,092
here. It has 280 levels and 323 loops, the largest with 1,622 categories. 97.6% of its
categories have at most 512 below them. How its real edits are spread isn't known, and the moves
here, taken at random, don't stand for them **[dot]**.

## 6. All or nothing

An update either happens whole or not at all **[dot]**.

1. *Check the whole batch:* every number in range, every fact to be taken out there as often as asked.
2. *Work it out aside:* the links of every row it touches, each word to be written and where, the new
   counts and numbers of children. Each must lie in its range and no place may come twice. Every row is
   read through its writes: it must hold its new links, in a place that is its own. The sweeps
   write to scratch buffers only. If a row finds no room, both tables are made anew, aside as well.
3. *Commit:* the card first, each launch waited for and checked, then the pick and the margins around every
   buffer. Then the host. It keeps a journal of what it overwrites, and letting go of that is the one
   step that makes the new state the true one **[dot]**.

| it stops | what is left |
|---|---|
| in 1, or in the host's part of 2 | everything as it was, and in use |
| for want of the card's memory, before a sweep's first launch | the same |
| in a sweep, for any other reason | every table as it was, but a kernel gone wrong may have written anywhere, so they are out of use |
| in the commit to the card | the host as it was, the card's tables out of use |
| in the commit on the host | the same, once the journal is played back; if that fails too, it is played back again later |
| a question that can't be read, or whose table isn't the host's | the card's tables out of use |

Out of use means that no question is answered and no update taken until `rebuild()` has made the
card's tables anew from the host's, after playing back a journal that is still there. The same update can then be given again. A whole recount is a way
to get the counts in step 2, so it takes the batch once like any other.

Updates and questions wait for each other. An engine has one `Live`'s tables at a time: a second one on
it puts the first out of use. The lock is the engine's, so those two wait for each other as well, and
only the one whose tables they are can release them **[dot]**. No buffer is made that would leave less
than 1 GiB of the card free.

## 7. What is built, and how it is checked

| file | |
|---|---|
| `wam_circuit_py/ptx_sweep.py` | the wanted columns in `Layout`; the pick over rows with gaps, `emit_pick_ptx(live=True)` |
| `wam_circuit_py/ptx_sweep_diffs.py` | `Rows`, `Live`, the writing kernel, `CardEngine` and `NumpyEngine` |
| `examples/ptx_category_neighbours/gpu_check_diffs.py` | the watched run on a card, and its rehearsal |
| `tests/test_ptx_sweep_diffs.py` | the tests |
| `prototypes/ptx_sweep_diffs/model.py` | the model that the design was tried on |

The sweep's kernel and the packed pick are to the letter what ran on John's card; a test holds them to
it. The facts have two columns so far.

**Tests, no GPU**

- *After every update* both answers are compared with walks that share no code with the sweep or the pick, and
  with SWI running the programs while it retracts and asserts the same facts. The tables are compared
  word for word.
- *The three printed kernels* run in the interpreter of the first two, through the code that would launch them.
- *Broken off at every step.* The driver fails at its first call in an update, then at its second, and so on to
  the last, for an update in parts, a whole recount and tables made anew. Each time the host is as
  it was, no question is answered, and after `rebuild()` the same update gives the right answers. The
  same goes for a write on the host that fails, and for failures while that is undone.
- *A proposed edit with any number of it changed,* or any write left out, is turned down.
- *Faults put in on purpose:* 8 in the kernels, such as gaps read as links, are tests. 14 in the host's code were
  tried by hand, and all show.
- *The model* was right on 28,800 updates of small graphs, 8,021 of which changed loops, and on 200 of each
  real slice. After 398 moves at full size, its counts and picks were those of #4734's C++ program.

- *At full size, without a card:* the run of section 8 was rehearsed on the stand-in with the simulator in the
  card's place, and fewer moves. After 131 updates with 2,480 moves all counts and picks are those of the C++
  program on the changed graph. So they are after one batch of 1,000 moves of any size, which was too much
  work and became a whole recount, and 10 single moves on top.

In that rehearsal the host needed, without the simulated kernels:

| moved at once | updates | median, ms | 90% within | slowest |
|---|---|---|---|---|
| 1 | 120 | 30 | 101 | 3,916 |
| 10, with at most 512 below each | 6 | 208 | | 386 |
| 100, likewise | 3 | 632 | | 806 |
| 1,000, likewise | 2 | 2,201 | | 2,201 |

Writing the changes into the tables took 0.07 to 3 ms of it in NumPy. What the card adds
is in the next section.

## 8. Results on the card

One run at 21fe166f on John's GTX 1660 SUPER (6 GB, driver 591.74, WSL2), with nothing else heavy
running. The receipt says `complete`. It and the log are in
[`results/gpu_sweep_diffs.jsonl`](../../examples/ptx_category_neighbours/results/gpu_sweep_diffs.jsonl).
110 s in all, and 3.0 GB of the host's memory at most.

- **Small graphs:** 60 graphs, 300 updates, no answer wrong.
- **The full graph:** it starts from the counts and picks that are known. 218 updates make 3,800 moves of a
  link, and 64,550 counts then differ from those at the start. At the end all counts are those of a recount by the sweep as it was merged, all
  picks are those worked out from the facts, and the facts are the ledger's. This was compared once, after
  the last update. In between, every table's writes were checked for their range, not the answers.

| moved at once | updates | median, ms | 90% within | slowest |
|---|---|---|---|---|
| 1, of any size | 200 | 92 | 128 | 3,479 |
| 10, likewise | 10 | 185 | | 793 |
| 100, likewise | 5 | 1,571 | | 10,883 |
| 1,000, each with at most 512 below it at the start | 3 | 1,285 | | 1,424 |

Where the time goes, medians of the updates that were done in parts, in ms:

| moved at once | host | sweeps | writes | pick | all |
|---|---|---|---|---|---|
| 1 | 57 | 13 | 0.6 | 22 | 92 |
| 10 | 127 | 25 | 0.9 | 22 | 185 |
| 100 | 530 | 83 | 1.5 | 46 | 693 |
| 1,000 | 1,049 | 153 | 1.2 | 5 | 1,285 |

- **The host sets the time,** as expected: NumPy's two searches and the two small layouts. The estimate was under
  100 ms for a median move. For scale, the whole job takes 11.4 s, 8.3 s of them for the graph.
- **The pick's launch took about 4, 20 or 43 ms,** for dozens of updates in a row each, though it picks for
  all categories every time. The rows it reads change a little with each update. The log doesn't say why, and
  the card's clock wasn't measured. So differences of some 10 ms between rows mean nothing.
- **The slow ones:** the slowest single move changed what is above 244,113 columns. 194 of 200 took
  under 200 ms.
- **Two whole recounts,** both among the batches of 100, at 10.8 and 10.9 s. The slowest move had 86% of the work
  that leads to one and took 3.5 s, so the limit of half the whole graph's work may be careful **[dot]**. Those
  are different updates, and nobody has timed one both ways. It stays at half until that is done, with #4755,
  which makes recounts cheaper.
- **No row ran out of room** in a way that made the tables anew. The small graphs did that 49 times.

The moves are made up: a random link's child goes under another random link's parent. Real edits may be
smaller, and these times are from one run on one card.

## 9. The host's part in C++

`Live(..., native=Native())` has the library of [PTX_CLOSURE_SWEEP_DESIGN.md](PTX_CLOSURE_SWEEP_DESIGN.md),
section 9, do what sets the time above: the searches down and up, and the two small layouts. What
changes, where each thing runs, the writes, the tables and the kernels are as before.

- **The search,** `Native.reach`, goes over the padded rows as they are, with the changed rows' new lists in place of
  the old ones. It gives the nodes in order and, for a layout, their links renumbered. One bit for each category
  says whether it was seen, and the number of bits before it is its new number, so nothing is sorted.
- **The small layouts** are `Layout`'s with `wanted` columns, number for number, and their launches are prepared and
  checked by the library as for a whole graph. `certify` proves them too: it takes the wanted nodes, and
  refuses a layout that has columns for others.
- **The limit is the same.** The work is counted as NumPy counts it, gaps too, and the search stops as soon as it is over.
  So an update goes the same way, in parts or as a whole recount, with or without the library.
  The limit is a finite number from 0 on, and `Live` refuses a `share` that isn't one.
- **What the search goes by.** The rows are those of the last update that took, and nobody may write to them during the call,
  which lets other threads run. `Live` holds its engine's lock for that. Every place, length and link that is read is
  held to the arrays, on the second look too, so a damaged row can't lead outside them. But a damaged row that the search doesn't
  come to goes unseen, and the search doesn't look whether rows overlap: `Rows.check` does that for every
  edit. New lists have no gaps, and one that has is refused **[dot]**.
- **What fails, fails before anything is written,** damage and lack of memory alike, and the update can be given again. That is
  never taken for too much work, which leads to a whole recount.
- **The run that is known.** On a card, `gpu_check_diffs.py` holds every update to the log of section 8's run: its way,
  columns, rows, work, number of changed counts, and at the end the same counts, picks and facts. So a
  limit that shifted would show even if the answers were right **[dot]**. `--like` does the same for two rehearsals.
- **NumPy stays the definition,** and what `Live` does unless it is given a library. `gpu_check_diffs.py` takes the library by default
  and NumPy with `--prepare numpy`, and its receipt says which. The recount at its end stays NumPy's, so
  that it shares nothing with the updates.

**Checks, no GPU.** For 600 random graphs with columns for some nodes, the layout and its launches are NumPy's, and the proof holds for
both. Searches over 400 random tables with gaps and moved rows, as they are and with new lists, give NumPy's nodes, links
and work, with the limit at the work that it takes, just over that and just under it. 480
updates were done twice, with and without the library: each says the same of itself, and the counts, picks and
facts are the same, and right. Damaged rows and lists are refused. 16 faults put into the C++ by hand are all found.
The sanitizers run the new calls on 3,000 small tables, on damaged ones, and on one with every allocation failing in turn.

**At full size, no GPU.** The run of section 8 was rehearsed twice at d8cb5d3be on the stand-in, with the library and with NumPy,
the simulator in the card's place: 47 updates with 290 moves. Both say `complete`, and agree in every update's
way, rows, work and number of changed counts, and in the hashes of all answers. 45,262 counts differ from those at the start, and all
counts and picks at the end are those of #4734's C++ program on the changed graph. After the review the library's
run was repeated at ace1f21f9, held to NumPy's log with `--like`, and is `complete`.

The searches and small layouts alone, on one machine with 4 cores in the cloud, NumPy and the library in turn on the same moves:

| moved at once | updates in parts | NumPy, median ms | C++, median ms | C++, slowest |
|---|---|---|---|---|
| 1 | 119 | 32 | 8 | 157 |
| 10, with at most 512 below each | 8 | 159 | 46 | 83 |
| 100, likewise | 3 | 622 | 159 | 178 |
| 1,000, likewise | 1 | 2,127 | 494 | |

So about a quarter of the time. For one move that leaves about 3 ms of other work on the host before the writes, and 270 ms
for 1,000 moves, nearly all of it Python and NumPy over the changed rows.

**On the card.** One run at cb2090df on the card of section 8, with the same graph, moves and limits. The receipt says `complete`. It
and the log are in [`results/gpu_sweep_diffs_native.jsonl`](../../examples/ptx_category_neighbours/results/gpu_sweep_diffs_native.jsonl).
69 s in all, and 2.8 GB of the host's memory at most. All 218 updates say what section 8's log says of
them, apart from the times: way, columns, rows, work and number of changed counts. So do the hashes of the
counts, picks and facts at the end, and NumPy's recount gives those counts too. The 300 updates of small graphs are right.

| moved at once | updates | median, ms | section 8's | slowest, ms | section 8's |
|---|---|---|---|---|---|
| 1, of any size | 200 | 18.5 | 92 | 982 | 3,479 |
| 10, likewise | 10 | 40 | 185 | 154 | 793 |
| 100, likewise | 5 | 360 | 1,571 | 4,184 | 10,883 |
| 1,000, each with at most 512 below it at the start | 3 | 395 | 1,285 | 441 | 1,424 |

Medians of the updates that were done in parts, in ms, this run and then section 8's:

| moved at once | host | sweeps | pick | all |
|---|---|---|---|---|
| 1 | 5.1, 57 | 5.6, 13 | 5.6, 22 | 18.5, 92 |
| 10 | 15, 127 | 8, 25 | 5.6, 22 | 40, 185 |
| 100 | 75, 530 | 18, 83 | 5.6, 46 | 130, 693 |
| 1,000 | 194, 1,049 | 76, 153 | 5.2, 5 | 395, 1,285 |

- **From 92 to 18.5 ms is what was observed,** over all 200 single moves. What the C++ replaces was timed by itself: the host's
  part, from 57 to 5.1 ms.
- **The card's own steps were quicker too,** with the same kernels and launches, and why isn't known. Every pick's launch took 4 to 5 ms this
  time. In section 8's run 84 of 213 took under 8 ms and the others about 20 or 43. Nothing else about the
  card was measured, so how much of the whole difference is the C++'s can't be said.
- **A look back at a part of the moves,** chosen after the runs: of the single moves done in parts, 80 had a pick launch under 8 ms in
  both runs. Their median went from 77 to 19 ms, and the host's part from 59 to 5.5. Choosing by a time that was measured
  can change which moves are looked at, so this shows how the result holds up, and is no measure of the gain **[dot]**.
- **No single part sets the time of one move now.** The host, the sweeps and the pick take 5 to 6 ms each.
  From 10 moves on the host is still the largest, and 10 to 115 ms of other work before the writes, most of it in
  Python and NumPy, come on top.
- **The whole recounts** took 4.2 s, not 10.8, with #4755's preparation. The slowest move, with 86% of the work that leads to
  one, took 1.0 s. Those are still different updates, so the limit of half stays until one is timed both ways.
- **All but 3 of 200 single moves** took under 50 ms. The other three took 80, 282 and 982 ms, and the last changed what is above 244,113 columns.

It is one run on one card, with made-up moves.

## 10. Steps

Each needs John's word before it starts.

1. *Done:* the above, in the cloud.
2. *Done:* one run on John's card, `gpu_check_diffs.py run`. Small graphs first, then the full
   graph from its known counts and picks, then a fixed list of moves. The moves come from
   a ledger of the facts that shares nothing with what is checked **[dot]**. The watcher draws them again
   from the file, and holds every line of the log and every file against them, byte for byte. A rehearsal
   that is given the counts at the start doesn't count again at the end. Its receipt says so, and the C++
   program has to do it.
3. *Done:* compiled searches and small layouts, section 9, and one run on the card with them.
4. The same moves on the processor alone, to see what the card adds (#4768). New and deleted categories.
