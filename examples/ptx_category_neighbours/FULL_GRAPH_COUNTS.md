# Counting descendants on the full category graph

**Status:** run once on the full graph, on 31 December 2026, on a processor only. The run
was complete, with no wrong count. See [Results](#results). A GPU version, lowered from a Prolog
program, gives the same counts:
[PTX_CLOSURE_SWEEP_DESIGN.md](../../docs/proposals/PTX_CLOSURE_SWEEP_DESIGN.md).

[DESCENDANTS.md](DESCENDANTS.md) counts what lies below each category with one
bitset per category. That works for a slice of 14,000 categories. The full
English graph has about 2.6 million, and a bitset each would take 850 GB.
[`full_graph_counts.cpp`](full_graph_counts.cpp) gets the same exact counts in
blocks, and measures how close sketches come. It answers three questions:

1. How long do exact counts take on a processor?
2. Do sketches change which parent is picked, and by how much?
3. How many levels does the graph have, and how much work is in each? A GPU
   version launches one kernel per level and block, so its cost hangs on this.

Suggested by a reader of the video's Reddit thread, who proposed HyperLogLog;
the block idea and its use on a GPU came out of the discussion with John.

## How it counts

A *span* is what it was: the distinct categories below one, and none of its own
cycle. Loops are collapsed first (Tarjan), so children always come before parents.

- **`dense`:** the categories are split into blocks of, say, 8,192. Every
  component with children gets 8,192 bits. Level by level, a parent ORs its
  children's bits, counts them, and only then adds its own members. The next
  block uses the same memory. The blocks don't overlap, so the sums are exact.
- **`mixed`:** a component with at most 512 categories below it keeps them as a
  sorted list, which is its count. Only the larger ones get bits.

A block's row that stays empty is skipped. HyperLogLog splits the same way, by
register: 1,024 of 4,096 at a time gives the same sums as all at once.

## What is compared

| | |
|---|---|
| exact | `dense` and `mixed` against each other, and a sample against walks down and up |
| `hll` | 4,096 one-byte registers, merged up the levels |
| `lists_then_hll` | exact to 512, HyperLogLog above |
| `kmv` | the 512 smallest 64-bit hashes, exact below that |

Sketches use five hash seeds. A pick is DESCENDANTS.md's: a parent with 2 to 32
children, the smallest span, the first link on a tie. A wrong pick that ties with
the right one is counted apart from one that is larger.

A time runs from the links as numbers in memory to every span: collapsing loops,
laying out the rows and the sweep. Reading the file is timed apart. Each width of
the bits runs once, only to choose one. The chosen width of each method then runs
five times with all threads, and the faster method five times with 1 and 4 as well.
The medians of those are the times to quote. Each sketch
runs five times from the links on as well, beside its merge alone.

## Results

One run at 5ba6501f6 on John's PC (i7-10700KF, 8 threads, WSL2), 430 seconds, 3.6 GB at
most. All 1,215 walks agreed, and `dense` and `mixed` agreed on every component. The log is
[`results/full_graph_counts.jsonl`](results/full_graph_counts.jsonl).

**The graph:** 2,624,238 categories and 9,914,840 links. 1,442,937 components, 55%, have
nothing below them. There are 280 levels, but the first ten hold 97% of the components and
200 levels hold fewer than 100 each. The largest span is 2,622,680, nearly everything.

**Exact counts,** links in memory to every span, medians of five:

| method, 8,192 bits | threads | seconds | loops | rows | sweep |
|---|---:|---:|---:|---:|---:|
| `mixed` | 8 | **4.80** | 0.82 | 2.27 | 1.73 |
| `mixed` | 4 | 5.02 | 0.80 | 2.48 | 1.72 |
| `mixed` | 1 | 7.37 | 0.80 | 3.76 | 2.79 |
| `dense` | 8 | 6.32 | 0.78 | 0.35 | 5.21 |

Reading and numbering the names takes another 3.2 seconds. Skipping empty rows matters:
`dense` without it took 127 seconds, in one run.

**Sketches,** 8 threads, five hash seeds. Wrong picks are of 1,459,379 categories with
several eligible parents, ties left out:

| | seconds | error on large spans | larger parent picked | .. by over 5% |
|---|---:|---:|---:|---:|
| `kmv` | **2.25** | 3.7% to 4.5% | 2,405 to 3,014 | 70 to 92 |
| `lists_then_hll` | 3.87 | 1.3% to 1.7% | 1,452 to 1,932 | 0 to 1 |
| `hll` | 7.28 | 1.3% to 1.7% | 2,524 to 3,002 | 205 to 255 |

**The picks:** the smallest span picks another parent than the fewest children for 318,686
categories, 14.8% of those with an eligible parent. On the two slices it was 10.4% and 12.0%.

### What this says

- Exact counts are fast enough to be the default on this graph.
- By the plan's bar, a sketch has to halve the exact time. KMV does, narrowly (2.1 times),
  with about 0.2% of the picks wrong. HyperLogLog doesn't, with or without lists.
- The plan's bar for a GPU is 3 times faster than the best processor time, so 1.60 seconds.
  `dense` spends 1.13 of them on loops and rows before the sweep. That leaves about 0.47
  seconds for a sweep that takes 5.21 here, 11 times faster, with one launch per level and
  block: 78,516 of them, or 39,643 at 16,384 bits.
- *Worked out, not measured:* at the card's peak of 336 GB/s the reads and writes alone take
  0.15 to 0.23 seconds, which leaves 4 to 6 microseconds for each launch. So the planned
  version would only just reach the bar if everything went at peak speed. Putting many
  small levels in one launch, or preparing the rows on the card, would have to come first.
  A GPU can still make sense where the counts are needed on the card or rebuilt often.

## Running it

```bash
F=examples/ptx_category_neighbours/full_graph_counts.py
python3 $F run data/benchmark/enwiki_named/category_parent.tsv --full \
  --out NEW_FOLDER --commit $(git rev-parse HEAD)
python3 $F report NEW_FOLDER
```

It needs `g++` and installs nothing. The graph is only read. `--full` asks for the
file that `full_graph_loops.py` counted, by hash, and for that count's numbers of
categories, links and loops, which come from other code. The run doesn't start on a
busy machine, or with less than 7 GB of memory free.

It stops at 5 GB of memory or 20 minutes. What it uses is looked at ten times a
second, which a fast allocation could outrun. So the system also refuses it more than
6.5 GB of address space. Compiling has its own limit of 5 minutes.

A count that differs from its walk or between the two ways, or a sketch whose parts
don't add up, stops the run before anything is timed. Each step is written to
`log.jsonl` as it ends. `receipt.json` says `complete`, `incomplete` (something was
left out, and what) or `failed`. Tests: `tests/test_full_graph_counts.py`.
