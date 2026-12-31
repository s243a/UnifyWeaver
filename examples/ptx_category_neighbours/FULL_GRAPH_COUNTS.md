# Counting descendants on the full category graph

**Status:** the program and its tests. It has not run on the full graph yet.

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
