# Keeping the counts and picks right while links change

**Status:** a design, January 2027. dot reviewed the first draft (434836a5) and cleared the argument
and the direction; its conditions for building are folded in and marked **[dot]**. A model in NumPy
is right on every update it was checked on. No kernel is written and nothing here ran on a
card. It builds on [PTX_CLOSURE_SWEEP_DESIGN.md](PTX_CLOSURE_SWEEP_DESIGN.md), the sweep and the pick.

The idea is John's (1 January 2027): keep the kernel, and bring the graph up to date with diffs
instead of preparing it again, for "essentially a realtime workflow". So is the padded table of
section 4. The whole job takes 11.4 s on his card, and 8.3 s of that prepares the graph.

## 1. In short

- **The kernels are loaded once.** They don't depend on the graph, which is an input. The run
  on small graphs and the one on all of Wikipedia used the same two.
- **A changed link changes little.** Only what is below it can be newly counted or no longer,
  and only for what is above it. So sweep those columns on that small part of the graph, as it
  was and as it is, and add the difference to the counts. The merged sweep kernel does it as it
  stands, on a small input.
- **The parents stay on the card,** in rows with room to spare. An edit writes a few numbers,
  and every category's closest parent is picked again. That took 6 ms with rows without gaps; with
  them it has to be measured.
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
- *The layout* needs one addition, a list of wanted columns. Today every node has one. It becomes part
  of `Layout`, with the number of nodes and of columns kept apart, not a change made from outside
  as in the model **[dot]**. With all columns wanted, the layout stays as it is now.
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
  the card did it in 6 ms, without gaps. A list of them comes only if the new time asks for it
  **[dot]**. Such a list is long too: 7,000 categories at the median for one move, 78,000 for ten.
- *Writing the changes* needs a third kernel: `table[index[i]] = value[i]`, each index once. It
  serves the parents, the numbers of children and the counts.

The sweep gets its small graph packed and without gaps, since a new one is made each time. At 8,500
rows that is some 100 KB.

## 5. What it costs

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

**When a recount is due [dot].** When the work expected is more than a whole recount measured on the
same machine, or passes a limit on memory. Columns alone don't say it: one column can have a wide
graph above it. So it goes by the nodes, links and launches of both sides, rows times slices, and
bytes, with limits that stop the searches early. Nothing has changed at that point. Updates
that are given up this way are logged with the rest, so that the times aren't those of the
easy ones only.

**Wikipedia itself differs.** Its categories have 4,698 others above them on average, against 3,092
here. It has 280 levels and 323 loops, the largest with 1,622 categories. 97.6% of its
categories have at most 512 below them. How its real edits are spread isn't known, and the moves
here, taken at random, don't stand for them **[dot]**.

## 6. How it is checked

`prototypes/ptx_sweep_diffs/model.py` runs the steps above through the merged simulators.

- **Small graphs:** 28,800 random updates of up to 8 facts, each compared with plain walks over sets that
  share no code with the sweep. 8,021 of them changed which categories are on a loop. Links to
  oneself, repeats, a fact taken out and put back, and a parent at the limit of 32 children are among
  them. The padded rows hold the same lists in the same order after every update.
- **Faults put in on purpose:** 12 wrong versions are caught. Among them are columns without what is
  below the link, a repeat taken from the wrong end, a full row that moves with too little room.
- **The two real slices,** with their loops: 200 updates each, then a whole recount. No count or pick differs.
- **Full size:** after 398 moves, #4734's C++ program counted the changed graph afresh. All 2,626,599
  counts and picks are the same. 52,336 counts had changed since the start.

Still to be built: the kernel's gap test, the third kernel, the padded table on the card. They
go through the PTX interpreter, as the first two did.

```bash
python3 prototypes/ptx_sweep_diffs/model.py check --seed 1        # a few seconds
python3 prototypes/ptx_sweep_diffs/model.py slices
```

## 7. All or nothing

An update either happens whole or not at all **[dot]**. The model doesn't do this; it is there for the
arithmetic.

1. *Check the whole batch:* every number in range, every fact to be taken out there as often as asked.
2. *Work it out aside:* the lists and numbers of children after the update, the change of each count,
   every word to be written and where. Each new count must lie in 0..n-1, each address in its
   table, each row that moves must find room.
3. *Commit:* write to the card, then to the host's copy.

An error before the commit leaves everything as it was. After an error during it the card's tables are
marked unusable, no question is answered from them, and they are made anew from the host's last
good state. Tests break an update at every step, on purpose, and look at what is left.

## 8. Steps

Each needs John's word before it starts.

1. In the cloud: the wanted columns in `Layout`, the update on the host as in section 7, the padded
   table, the gap test and the writing kernel. The sweep kernel isn't touched. Tests cover no wanted
   columns, some members of a loop only, links to oneself, and picks worked out by SWI.
2. One run on John's card: a fixed list of edits on the full graph, each update timed in its parts, with
   the pick over padded rows, the writes and what was given up. A whole recount at the end must agree.
3. Compiled searches, if step 2 shows that they set the time. New and deleted categories.
