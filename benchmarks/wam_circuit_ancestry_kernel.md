# A15 Ancestry Kernel: Parent Walk, Chain Table, Binary Lifting, DFS Intervals

This note turns "Worked Example: Ancestry as an Exact Graph Kernel" in
`docs/proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md` (merged in #4445) into
an executable benchmark. It asks two questions:

1. **`ancestor_at(Node, I)`:** for a principal-parent forest with known
   node IDs, how do a plain parent walk, a precomputed chain table and
   binary lifting compare? The comparison covers exactness, table size,
   dependent reads, lowered circuit depth and speed on the backends we
   already have.
2. **`is_ancestor(A, Node)`:** for the yes/no question, what do DFS
   interval labels buy over walking the path?

It is a standalone kernel. `category_ancestor/4`
(`examples/benchmark/effective_distance.pl`) is unchanged: it handles
multi-parent graphs, a visited set, `max_depth(10)` and hop sums, none of
which these tables cover.

## Setup

- **Code:**
  - `src/unifyweaver/targets/wam_circuit_ancestry.pl`: forest generator,
    parent-walk oracle, host tables, lowerings and metrics.
  - `tests/test_wam_circuit_ancestry.pl`: parity tests, benchmark driver
    and NumPy export.
  - `benchmarks/wam_circuit_ancestry_numpy.py`: NumPy replay.
- **Encoding:**
  - Node IDs run 1..N. NONE = 0, with `parent(0) = 0`, so NONE is an
    absorbing row and no read goes out of range.
  - IDs are topological (parent < child).
  - D is the maximum depth; L is the bit length of D (0 when D = 0).
  - All values and addresses stay within the exact-mode FP32 range
    (±2^24).
- **Forests:** synthetic and deterministic (`anc_gen_forest/5`; LCG seed).
  Each has a spine, so its depth reaches D.

  | Forest | N | Roots | D | L |
  |---|---:|---:|---:|---:|
  | wide | 2000 | 16 | 12 | 4 |
  | deep | 2000 | 4 | 48 | 6 |
  | flat | 2000 | 2000 | 0 | 0 |

- **Strategies:** all use existing Circuit IR ops (`affine`, `boolean`,
  `select`, `reglu`, `index_read`). Inputs are wires `q_node`, `q_hop` and
  `q_anc`; the output is wire `out`.

  | Strategy | Tables | What it does |
  |---|---|---|
  | `walk(I)` | parent | `min(I, D+1)` chained reads; after D+1 reads every start is NONE |
  | `walk_runtime` | parent | D masked rounds (read, compare, select), then the `I ≤ D` guard |
  | `chain(I)` | chain `(N+1)(D+1)` | one read at `V(D+1)+I`; `I > D` is NONE at compile time |
  | `chain_runtime` | chain | mask the hop, then address, one read, guard |
  | `lift(I)` | L jump tables `N+1` | one read per set bit of I; `I ≥ 2^L` is NONE at compile time |
  | `lift_runtime` | L jump tables | L rounds, largest jump first (compare, read, select, subtract), then the explicit `I < 2^L` guard |
  | `interval` | tin, tout | `tin[A] ≤ tin[V] < tout[A]`: three independent reads, one boolean |
  | `walk_is_ancestor` | parent | D chained reads, OR of equality hits (baseline for `interval`) |

  `tin` is numbered from 1 and `tout = tin + subtree size`. NONE gets
  `tin = tout = 0`, so it is never inside an interval and has none of its
  own. A guard whose else branch is NONE is one `reglu(out, Ok, X)`.
- **Metrics:**
  - *Reads* counts `index_read` ops.
  - *Width* is the most ops at one SSA level. A `boolean` op counts once,
    however large its expression, so `walk_is_ancestor`'s OR of D + 1
    equality tests is width 1.
  - *Dependent reads* is the most reads on one dependency path.
  - *Ops* and *SSA depth* come from `bundle_circuit_metrics/4` after macro
    expansion: the same "actual lowered depth" as Slice 1.
- **Host work vs. circuit work:**
  - *Host:* building the tables once (timed per table), and writing the
    query wires per query ("prep").
  - *Circuit:* `cir_eval_compiled/4` (Prolog) or the per-op NumPy
    evaluator ("eval") only.
  - The *host* rows of the latency table are pure Prolog lookups on the
    host-built tables, with no circuit involved.
- **Timing:** 300 queries per row, after a warm-up pass. Prep and eval
  latencies are per-query medians. *Batch q/s* times one loop over the
  same 300 queries. Host lookups below about 0.5 µs sit at the timer floor,
  so use their batch q/s instead.
  - `ancestor_at` queries: node uniform over 0..N (NONE included), hop
    uniform over 0..D+2, and every tenth query at hop `2^L + 1`.
  - `is_ancestor` queries: half are true ancestors, half random pairs.
- **Environment:** SWI-Prolog 9.0.4, NumPy 2.5.3 (Python 3), 4 vCPU Linux
  container. Single-threaded.

## Parity

`tests/test_wam_circuit_ancestry.pl` checks every lowering against the
plain Prolog parent walk (`anc_walk/4`, `anc_walk_is_ancestor/3`), with
exact output and status `ok`, on six forests:

- `rand6`: D = 6, L = 3. Hop 7 is inside the jump range but past D; hop 8
  is past the range.
- `seven`: D = 7, so `2^L = D + 1`.
- `pow8`: D = 8, L = 4.
- `flat`: a depth-zero forest.
- `hand`: a hand-built forest.
- `single`: a single-node graph.

Each forest is checked over every node 0..N with hops 0..D+2, `2^L − 1`,
`2^L`, `2^L + 1`, 1000 and 2^24. That covers:

- **Zero hops:** returns the node.
- **Roots:** one hop gives NONE.
- **NONE input:** stays NONE at every hop.
- **Depth-zero forest:** L = 0 and there are no jump tables.
- **Past the jump table's range:** `I ≥ 2^L` gives NONE. Without the guard,
  hop `2^L` has no low bits set, so every node would "reach" itself. A test
  pins this, and weakening the guard to `≤` fails it.

Fixed-hop variants are compiled once per hop. `interval` and
`walk_is_ancestor` are checked on every pair (A, V) in 0..N, including
NONE on either side and A = V.

The benchmark re-checks every timed query; all mismatch counts below are 0.
The NumPy replay checks the same queries and exits non-zero on any
mismatch.

## Results

### Host table build (Prolog; 4 bytes per entry at fp32)

| Forest | Table | Entries | KiB | Build ms |
|---|---|---:|---:|---:|
| wide | parent | 2001 | 7.8 | 0.16 |
| wide | chain | 26013 | 101.6 | 4.84 |
| wide | jumps (4) | 8004 | 31.3 | 1.09 |
| wide | tin + tout | 4002 | 15.6 | 3.54 |
| deep | parent | 2001 | 7.8 | 0.03 |
| deep | chain | 98049 | 383.0 | 12.45 |
| deep | jumps (6) | 12006 | 46.9 | 2.42 |
| deep | tin + tout | 4002 | 15.6 | 2.27 |
| flat | parent | 2001 | 7.8 | 0.04 |
| flat | chain | 2001 | 7.8 | 1.29 |
| flat | jumps (0) | 0 | 0.0 | 0.00 |
| flat | tin + tout | 4002 | 15.6 | 1.06 |

The chain table grows as (N+1)(D+1) and the jump tables as L(N+1). In
`deep` the chain is 8× the size of the jump tables. Build times are single
runs, so treat them as orders of magnitude.

### Lowered circuits

| Forest | Strategy | Reads | Dependent reads | Ops | SSA depth | Width |
|---|---|---:|---:|---:|---:|---:|
| wide | walk(12) | 12 | 12 | 12 | 12 | 1 |
| wide | chain(12) | 1 | 1 | 2 | 2 | 1 |
| wide | lift(12) | 2 | 2 | 2 | 2 | 1 |
| wide | walk_runtime | 12 | 12 | 74 | 38 | 14 |
| wide | chain_runtime | 1 | 1 | 5 | 5 | 1 |
| wide | lift_runtime | 4 | 4 | 30 | 14 | 4 |
| wide | walk_is_ancestor | 12 | 12 | 13 | 13 | 1 |
| wide | interval | 3 | 1 | 4 | 2 | 3 |
| deep | walk(13) | 13 | 13 | 13 | 13 | 1 |
| deep | chain(13) | 1 | 1 | 2 | 2 | 1 |
| deep | lift(13) | 3 | 3 | 3 | 3 | 1 |
| deep | walk_runtime | 48 | 48 | 290 | 146 | 50 |
| deep | chain_runtime | 1 | 1 | 5 | 5 | 1 |
| deep | lift_runtime | 6 | 6 | 44 | 20 | 4 |
| deep | walk_is_ancestor | 48 | 48 | 49 | 49 | 1 |
| deep | interval | 3 | 1 | 4 | 2 | 3 |
| flat | walk_runtime | 0 | 0 | 2 | 2 | 1 |
| flat | chain_runtime | 1 | 1 | 5 | 5 | 1 |
| flat | lift_runtime | 0 | 0 | 2 | 2 | 1 |
| flat | interval | 3 | 1 | 4 | 2 | 3 |

The dependent reads match the proposal's cost table:

- Fixed `lift(13)` is 3 reads (13 = 8 + 4 + 1).
- Runtime lifting is L reads.
- The chain is 1 read.
- The walk is I reads, or D reads at runtime.

The actual lowered depth adds the arithmetic around each read:

- `walk_runtime` is 3D + 2.
- `lift_runtime` is 3L + 2.
- `chain_runtime` is a constant 5.
- `interval` is a constant 2.

SSA depth counts IR ops, not transformer layers. It is not a claim about
how many MLP blocks a lowering would need.

### Warm latency: Prolog reference evaluator

| Forest | Question | Method | Prep µs | Lookup/eval µs | Batch q/s |
|---|---|---|---:|---:|---:|
| wide | ancestor_at | host walk | - | 0.95 | 923,178 |
| wide | ancestor_at | host chain | - | 0.48 | 2,267,191 |
| wide | ancestor_at | host lift | - | 1.19 | 945,373 |
| wide | ancestor_at | circuit walk_runtime | 5.96 | 270.84 | 3,503 |
| wide | ancestor_at | circuit chain_runtime | 5.48 | 110.63 | 8,431 |
| wide | ancestor_at | circuit lift_runtime | 5.72 | 112.30 | 8,116 |
| wide | is_ancestor | host walk | - | 0.95 | 946,795 |
| wide | is_ancestor | host interval | - | 0.48 | 2,275,391 |
| wide | is_ancestor | circuit walk_is_ancestor | 5.72 | 112.53 | 8,411 |
| wide | is_ancestor | circuit interval | 5.48 | 32.19 | 24,884 |
| deep | ancestor_at | host walk | - | 2.38 | 328,707 |
| deep | ancestor_at | host chain | - | 0.48 | 2,076,388 |
| deep | ancestor_at | host lift | - | 1.43 | 712,913 |
| deep | ancestor_at | circuit walk_runtime | 6.44 | 1118.90 | 880 |
| deep | ancestor_at | circuit chain_runtime | 6.44 | 473.02 | 2,062 |
| deep | ancestor_at | circuit lift_runtime | 5.96 | 165.70 | 5,617 |
| deep | is_ancestor | host walk | - | 1.91 | 389,082 |
| deep | is_ancestor | host interval | - | 0.48 | 2,192,145 |
| deep | is_ancestor | circuit walk_is_ancestor | 5.96 | 425.58 | 2,346 |
| deep | is_ancestor | circuit interval | 5.48 | 31.95 | 25,121 |
| flat | ancestor_at | host walk | - | 0.48 | 2,717,692 |
| flat | ancestor_at | host chain | - | 0.24 | 2,735,416 |
| flat | ancestor_at | host lift | - | 0.24 | 2,840,386 |
| flat | ancestor_at | circuit walk_runtime | 5.48 | 6.20 | 78,806 |
| flat | ancestor_at | circuit chain_runtime | 5.48 | 27.42 | 29,002 |
| flat | ancestor_at | circuit lift_runtime | 5.01 | 5.96 | 77,314 |
| flat | is_ancestor | host walk | - | 0.48 | 2,396,745 |
| flat | is_ancestor | host interval | - | 0.48 | 2,334,492 |
| flat | is_ancestor | circuit walk_is_ancestor | 5.25 | 5.48 | 82,500 |
| flat | is_ancestor | circuit interval | 5.72 | 34.33 | 23,941 |

The Prolog evaluator stores tables as lists, and `index_read` uses
`nth0/3`, so each read costs time proportional to its index. That is why
`chain_runtime` on `deep` (a 98k-entry table) is slower than
`lift_runtime`, even though it does one read instead of six. It is a
property of the reference evaluator, not of the chain strategy.

### Warm latency: NumPy evaluator (`benchmarks/wam_circuit_ancestry_numpy.py`)

| Forest | Strategy | Ops | SSA depth | Prep µs | Eval µs | Batch q/s | Mismatches |
|---|---|---:|---:|---:|---:|---:|---:|
| wide | walk_runtime | 74 | 38 | 1.97 | 153.86 | 6,181 | 0 |
| wide | chain_runtime | 5 | 5 | 1.42 | 11.95 | 70,764 | 0 |
| wide | lift_runtime | 30 | 14 | 1.65 | 65.99 | 14,146 | 0 |
| wide | walk_is_ancestor | 13 | 13 | 1.48 | 52.52 | 20,838 | 0 |
| wide | interval | 4 | 2 | 1.43 | 11.65 | 74,517 | 0 |
| deep | walk_runtime | 290 | 146 | 3.14 | 619.10 | 1,598 | 0 |
| deep | chain_runtime | 5 | 5 | 1.42 | 11.79 | 71,128 | 0 |
| deep | lift_runtime | 44 | 20 | 1.77 | 97.75 | 9,717 | 0 |
| deep | walk_is_ancestor | 49 | 49 | 1.83 | 182.52 | 6,079 | 0 |
| deep | interval | 4 | 2 | 1.39 | 11.44 | 74,323 | 0 |
| flat | walk_runtime | 2 | 2 | 1.38 | 5.33 | 135,138 | 0 |
| flat | chain_runtime | 5 | 5 | 1.42 | 11.83 | 70,761 | 0 |
| flat | lift_runtime | 2 | 2 | 1.40 | 5.36 | 136,234 | 0 |
| flat | walk_is_ancestor | 1 | 1 | 1.40 | 5.75 | 129,100 | 0 |
| flat | interval | 4 | 2 | 1.42 | 11.59 | 74,647 | 0 |

NumPy reads are constant-time, so eval time here tracks the op count:
about 2 µs of Python overhead per op. The public `evaluate_ops` copies
every table on each call. The script runs the same per-op evaluator on the
loaded state instead, so table copies are not counted as circuit work.

Re-run:

```bash
swipl -q -g run_tests -t halt tests/test_wam_circuit_ancestry.pl
```

```bash
swipl -q -g "consult('tests/test_wam_circuit_ancestry.pl'), run_ancestry_benchmark, halt." -t halt
```

```bash
swipl -q -g "consult('tests/test_wam_circuit_ancestry.pl'), dump_ancestry_numpy('/tmp/ancestry_cases.jsonl'), halt." -t halt
```

```bash
python3 benchmarks/wam_circuit_ancestry_numpy.py /tmp/ancestry_cases.jsonl
```

## Verdict

- **Exactness:** yes. All lowerings match the parent walk on every tested
  node, hop and pair, in both the Prolog and NumPy evaluators. That
  includes zero hops, roots, NONE, the depth-zero forest and hops past the
  jump range.
- **Depth:**
  - The chain table gives constant depth (5 at runtime, 2 for a fixed
    hop), at a cost of (N+1)(D+1) entries.
  - Binary lifting costs L dependent reads (3L + 2 lowered depth) with
    L(N+1) entries.
  - The walk costs D reads (3D + 2).

  For `deep` that is 5 vs. 20 vs. 146. Use the chain table when it fits in
  memory and in the 2^24 exact address range; otherwise use lifting. A
  fixed hop makes lifting cheaper still: popcount(I) reads.
- **is_ancestor:** DFS intervals answer with depth 2 and one dependent
  read, whatever the depth, versus D reads for the walk. This holds only
  for trees with a principal parent. The labels cannot express secondary
  parents.
- **Speed on existing backends:**
  - Neither evaluator runs ops in parallel, and neither batches queries. So
    latency follows the op count (NumPy) or the table indices (Prolog), not
    the SSA depth, and batch throughput is close to 1/latency.
  - Pure Prolog lookups on the host tables are roughly 20–1000× faster
    than the same method run as an interpreted circuit.
  - These numbers measure the reference interpreters. They say nothing yet
    about a GPU or a batched lowering.
- **Not covered:** multi-parent graphs, cycles, visited sets, hop sums and
  `category_ancestor/4`, which stays the general kernel.

## Follow-up (sketch only: not implemented, not run)

**Learned resolver in front of the exact kernel.** The proposal's
three-stage shape is: resolve a fuzzy key to a node ID, run an exact kernel
on that ID, then combine. This benchmark covers only the exact kernel. The
follow-up would measure the resolver on its own, on one held-out
node-resolution task shared by every arm.

- **Task:** each node has a key embedding (for example, its label). Each
  query is a different phrasing of a node's key with a gold node ID. The
  key table holds every node. Fits use training queries only. Thresholds
  are tuned on a validation split, and results are reported on held-out
  queries that no fit or threshold saw.
- **Data:** synthetic or public only. No private bookmarks.
- **First comparison: full-width keys vs. 64 and 32 dimensions.** Each
  arm ends with nearest-key lookup by cosine.
  - *Full width, rotated once offline:* fit query → key Procrustes in the
    full embedding dimension d, then apply the rotation to the key table
    once, offline. A query then needs no projection: it is scored directly
    against the stored keys, at d multiply-adds per key.
  - *64 and 32 dimensions:* project the key table onto a rank-r basis
    fitted on training data, fit an r × r rotation and fold it into the
    reduced keys (all offline). Each query is projected at d × r
    multiply-adds and scored at r per key. Compare at least two bases: PCA of the keys, and a basis fitted to
    preserve query–key dot products.

  The narrow basis is not assumed to win. Scanning k keys costs k·d at full
  width and d·r + k·r when the query has to be projected first, so full
  width uses less arithmetic whenever k < d·r / (d − r). For d = 384 that
  is about 77 keys at r = 64 and about 35 at r = 32. In a small branch,
  scanning a few full-width keys is cheaper than projecting the query
  again; the reduced basis pays off only on large candidate sets, or when
  one projection is shared across several lookups.
- **Gated variant, measured as a tradeoff:** a cheap narrow gate (r = 32 or
  64) shortlists a few plausible branches. Only when the choice is close,
  i.e. the top-two margin is below a threshold set on validation, are more
  dimensions spent: the shortlist is rescored at a wider rank or at full
  width. Deeper in the tree fewer candidates remain, so a narrower basis
  may be enough there. Siblings can also differ along a subtle direction
  the coarse basis dropped, though, so the dimension is not required to
  shrink at every layer. Compare per-level schedules (fixed, shrinking,
  widened on close calls), and report shortlist recall (gold branch kept),
  the fraction of queries escalated, and arithmetic per query alongside
  accuracy.
- **#51's basis: one candidate only.** s243a/auto-search-grammar#51 fits
  rank 64 on 384-dimensional MiniLM, on bookmark–folder pairs. As of
  `fe343ff` its runner excludes missing URLs and URL aliases from the
  fitting view and verifies the ordered cache shards against a manifest.
  Its fold 0 has not run: it waits for the #49 replay operator's trusted
  October manifest and for the replay checks to pass. Even if it then
  preserves S1's top-folder choices, that does not show it keeps the
  directions needed to match queries to node keys. So include it only as
  one more basis in the comparison above, only if its pilot turns out
  promising and the resolver uses the same embedding model, and let this
  task decide.
- **Costs, reported separately:**
  - *Projection:* d × r per query (none for the full-width arm), plus
    projecting or rotating the key table once, offline.
  - *Fit:* the SVD of a d × d cross-covariance vs. an r × r one, plus any
    basis fit.
  - *Lookup:* k × d vs. k × r dot products over the k keys scanned, or
    whatever index is used; for the gated variant, the gate plus any
    rescoring.
- **Accuracy:**
  - *Node-ID accuracy:* top-1 equals the gold node.
  - *Abstention rate:* below a margin threshold set on validation, the
    resolver returns NONE.
  - *Final ancestry accuracy:* `ancestor_at(resolved, i)` and
    `is_ancestor(a, resolved)` compared with the same kernels on the gold
    node.

  Final ancestry accuracy can be higher than node-ID accuracy, because a
  wrong node may share the queried ancestor. Report abstentions as their
  own column, not as errors, and give the error rate on answered queries.
- **Kernel:** reuse this benchmark's exact kernels unchanged. Kernel
  correctness is already established here, so any loss is attributable to
  the resolver.

No resolver code, model calls or embedding data are part of this PR, and
#51 is unchanged.
