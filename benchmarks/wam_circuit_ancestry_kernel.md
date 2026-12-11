# A15 Ancestry Kernel: Parent Walk, Chain Table (Padded and CSR), Binary Lifting, DFS Intervals

This note turns "Worked Example: Ancestry as an Exact Graph Kernel" in
`docs/proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md` (merged in #4445) into
an executable benchmark. It asks two questions:

1. **`ancestor_at(Node, I)`:** for a principal-parent forest with known
   node IDs, how do a plain parent walk, a precomputed chain table (padded,
   or stored as CSR) and binary lifting compare? The comparison covers exactness, table size,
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
- **Forests:** synthetic and deterministic (`anc_gen_forest/5,6`; LCG
  seed). Each has a spine, so its depth reaches D. The shape decides where
  the other nodes attach, and so how even the depths are, which is what
  decides CSR's saving.

  | Forest | Shape | N | Roots | D | L | Mean depth |
  |---|---|---:|---:|---:|---:|---:|
  | wide | uniform | 2000 | 16 | 12 | 4 | 6.53 |
  | deep | uniform | 2000 | 4 | 48 | 6 | 24.52 |
  | flat | uniform | 2000 | 2000 | 0 | 0 | 0.00 |
  | broom | broom: other nodes hang off a root | 2000 | 4 | 48 | 6 | 1.56 |
  | nearmax | nearmax: other nodes hang off the spine at depth D−4..D−1 | 2000 | 4 | 48 | 6 | 45.88 |

- **Strategies:** all use existing Circuit IR ops (`affine`, `boolean`,
  `select`, `reglu`, `index_read`). Inputs are wires `q_node`, `q_hop` and
  `q_anc`; the output is wire `out`.

  | Strategy | Tables | What it does |
  |---|---|---|
  | `walk(I)` | parent | `min(I, D+1)` chained reads; after D+1 reads every start is NONE |
  | `walk_runtime` | parent | D masked rounds (read, compare, select), then the `I ≤ D` guard |
  | `chain(I)` | chain `(N+1)(D+1)` | one read at `V(D+1)+I`; `I > D` is NONE at compile time |
  | `chain_runtime` | chain | mask the hop, then address, one read, guard |
  | `csr(I)` | `csr_off` (N+2), `csr_chain` (N + Σ depth) | two independent offset reads, length = end − start, explicit `I < length` check, then one chain read; `I > D` is NONE at compile time |
  | `csr_runtime` | `csr_off`, `csr_chain` | the same, with the hop masked by the check before the address |
  | `lift(I)` | L jump tables `N+1` | one read per set bit of I; `I ≥ 2^L` is NONE at compile time |
  | `lift_runtime` | L jump tables | L rounds, largest jump first (compare, read, select, subtract), then the explicit `I < 2^L` guard |
  | `interval` | tin, tout | `tin[A] ≤ tin[V] < tout[A]`: three independent reads, one boolean |
  | `walk_is_ancestor` | parent | D chained reads, OR of equality hits (baseline for `interval`) |

  CSR stores each node's chain unpadded: `csr_chain[csr_off[V] + I]` is
  `ancestor_at(V, I)` for `I ≤ depth(V)`, and NONE's chain is empty. There
  is no NONE padding to fall into, so the per-node length check replaces
  it: past a node's depth the packed array continues with the next node's
  chain, and the check returns NONE instead.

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
exact output and status `ok`, on eight forests:

- `rand6`: D = 6, L = 3. Hop 7 is inside the jump range but past D; hop 8
  is past the range.
- `seven`: D = 7, so `2^L = D + 1`.
- `pow8`: D = 8, L = 4.
- `flat`: a depth-zero forest.
- `hand`: a hand-built forest.
- `single`: a single-node graph.
- `broom6`: uneven depths (almost every node at depth 1, one spine to 6).
- `near6`: almost every node within 3 of the maximum depth 6.

Each forest is checked over every node 0..N with hops 0..D+2, `2^L − 1`,
`2^L`, `2^L + 1`, 1000 and 2^24. That covers:

- **Zero hops:** returns the node.
- **Roots:** one hop gives NONE.
- **NONE input:** stays NONE at every hop.
- **Depth-zero forest:** L = 0 and there are no jump tables.
- **Past the jump table's range:** `I ≥ 2^L` gives NONE. Without the guard,
  hop `2^L` has no low bits set, so every node would "reach" itself. A test
  pins this, and weakening the guard to `≤` fails it.
- **Past a node's own depth (CSR):** NONE, not the next node's chain. A
  test pins this, and weakening the CSR check to `≤` fails 17 assertions.
- **Empty forest (zero nodes):** rejected with a domain error, by both the
  constructor and the generator. Its packed CSR array would have no
  entries, yet the CSR lookup for NONE still reads packed index 0 before
  masking, which raised `incomplete`. Tests pin the rejection.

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
| wide | parent | 2,001 | 7.8 | 0.03 |
| wide | chain | 26,013 | 101.6 | 5.03 |
| wide | csr (offsets + packed) | 17,069 | 66.7 | 12.36 |
| wide | jumps (4) | 8,004 | 31.3 | 1.08 |
| wide | tin + tout | 4,002 | 15.6 | 3.55 |
| deep | parent | 2,001 | 7.8 | 0.03 |
| deep | chain | 98,049 | 383.0 | 15.73 |
| deep | csr (offsets + packed) | 53,051 | 207.2 | 7.99 |
| deep | jumps (6) | 12,006 | 46.9 | 1.76 |
| deep | tin + tout | 4,002 | 15.6 | 8.11 |
| flat | parent | 2,001 | 7.8 | 0.04 |
| flat | chain | 2,001 | 7.8 | 1.35 |
| flat | csr (offsets + packed) | 4,002 | 15.6 | 4.99 |
| flat | jumps (0) | 0 | 0.0 | 0.00 |
| flat | tin + tout | 4,002 | 15.6 | 1.18 |
| broom | parent | 2,001 | 7.8 | 0.03 |
| broom | chain | 98,049 | 383.0 | 8.04 |
| broom | csr (offsets + packed) | 7,126 | 27.8 | 6.14 |
| broom | jumps (6) | 12,006 | 46.9 | 1.66 |
| broom | tin + tout | 4,002 | 15.6 | 1.27 |
| nearmax | parent | 2,001 | 7.8 | 0.03 |
| nearmax | chain | 98,049 | 383.0 | 11.65 |
| nearmax | csr (offsets + packed) | 95,760 | 374.1 | 9.46 |
| nearmax | jumps (6) | 12,006 | 46.9 | 1.73 |
| nearmax | tin + tout | 4,002 | 15.6 | 1.27 |

The chain table grows as (N+1)(D+1) and the jump tables as L(N+1). In
`deep` the chain is 8× the size of the jump tables. Build times are single
runs, so treat them as orders of magnitude.

### Chain storage: padded vs. CSR (entries; 4 bytes each at fp32)

| Forest | Mean depth | D | Padded (N+1)(D+1) | CSR offsets (N+2) | CSR packed (N + Σ depth) | CSR total | CSR / padded |
|---|---:|---:|---:|---:|---:|---:|---:|
| wide | 6.53 | 12 | 26,013 | 2,002 | 15,067 | 17,069 | 0.656 |
| deep | 24.52 | 48 | 98,049 | 2,002 | 51,049 | 53,051 | 0.541 |
| flat | 0.00 | 0 | 2,001 | 2,002 | 2,000 | 4,002 | 2.000 |
| broom | 1.56 | 48 | 98,049 | 2,002 | 5,124 | 7,126 | 0.073 |
| nearmax | 45.88 | 48 | 98,049 | 2,002 | 93,758 | 95,760 | 0.977 |

CSR stores `(N+2) + N + Σ depth` entries against `(N+1)(D+1)`, so the
ratio is roughly `(2 + mean depth) / (D + 1)`. It saves most when depths
are uneven (`broom`: 7% of the padded size) and little when most nodes sit
near the maximum depth (`nearmax`: 98%). With every node at depth 0 the
offsets make CSR twice the size of the padded table (`flat`). The uniform
forests sit in between (54–66%).

### Lowered circuits

| Forest | Strategy | Reads | Dependent reads | Ops | SSA depth | Width |
|---|---|---:|---:|---:|---:|---:|
| wide | walk(12) | 12 | 12 | 12 | 12 | 1 |
| wide | chain(12) | 1 | 1 | 2 | 2 | 1 |
| wide | csr(12) | 3 | 2 | 8 | 7 | 2 |
| wide | lift(12) | 2 | 2 | 2 | 2 | 1 |
| wide | walk_runtime | 12 | 12 | 74 | 38 | 14 |
| wide | chain_runtime | 1 | 1 | 5 | 5 | 1 |
| wide | csr_runtime | 3 | 2 | 9 | 8 | 2 |
| wide | lift_runtime | 4 | 4 | 30 | 14 | 4 |
| wide | walk_is_ancestor | 12 | 12 | 13 | 13 | 1 |
| wide | interval | 3 | 1 | 4 | 2 | 3 |
| deep | walk(13) | 13 | 13 | 13 | 13 | 1 |
| deep | chain(13) | 1 | 1 | 2 | 2 | 1 |
| deep | csr(13) | 3 | 2 | 8 | 7 | 2 |
| deep | lift(13) | 3 | 3 | 3 | 3 | 1 |
| deep | walk_runtime | 48 | 48 | 290 | 146 | 50 |
| deep | chain_runtime | 1 | 1 | 5 | 5 | 1 |
| deep | csr_runtime | 3 | 2 | 9 | 8 | 2 |
| deep | lift_runtime | 6 | 6 | 44 | 20 | 4 |
| deep | walk_is_ancestor | 48 | 48 | 49 | 49 | 1 |
| deep | interval | 3 | 1 | 4 | 2 | 3 |
| flat | walk_runtime | 0 | 0 | 2 | 2 | 1 |
| flat | chain_runtime | 1 | 1 | 5 | 5 | 1 |
| flat | csr_runtime | 3 | 2 | 9 | 8 | 2 |
| flat | lift_runtime | 0 | 0 | 2 | 2 | 1 |
| flat | interval | 3 | 1 | 4 | 2 | 3 |

The dependent reads match the proposal's cost table:

- Fixed `lift(13)` is 3 reads (13 = 8 + 4 + 1).
- Runtime lifting is L reads.
- The padded chain is 1 read. CSR is 3 reads, 2 of them dependent: the
  two offset reads are independent of each other, and the chain read
  depends on the start offset.
- The walk is I reads, or D reads at runtime.

The actual lowered depth adds the arithmetic around each read:

- `walk_runtime` is 3D + 2.
- `lift_runtime` is 3L + 2.
- `chain_runtime` is a constant 5.
- `csr_runtime` is a constant 8, and `csr(I)` 7 (vs. 2 for `chain(I)`):
  the offset read, the length subtraction and the in-range check sit in
  front of the chain read.
- `interval` is a constant 2.

SSA depth counts IR ops, not transformer layers. It is not a claim about
how many MLP blocks a lowering would need.

### Warm latency: Prolog reference evaluator

| Forest | Question | Method | Prep µs | Lookup/eval µs | Batch q/s |
|---|---|---|---:|---:|---:|
| wide | ancestor_at | host walk | - | 1.19 | 907,858 |
| wide | ancestor_at | host chain | - | 0.48 | 2,246,949 |
| wide | ancestor_at | host csr | - | 0.48 | 2,062,772 |
| wide | ancestor_at | host lift | - | 1.19 | 990,780 |
| wide | ancestor_at | circuit walk_runtime | 6.20 | 278.23 | 3,466 |
| wide | ancestor_at | circuit chain_runtime | 5.48 | 110.86 | 8,433 |
| wide | ancestor_at | circuit csr_runtime | 5.72 | 115.16 | 8,183 |
| wide | ancestor_at | circuit lift_runtime | 5.96 | 114.92 | 7,797 |
| wide | is_ancestor | host walk | - | 0.95 | 903,296 |
| wide | is_ancestor | host interval | - | 0.48 | 2,090,185 |
| wide | is_ancestor | circuit walk_is_ancestor | 5.72 | 113.49 | 8,180 |
| wide | is_ancestor | circuit interval | 5.72 | 32.42 | 24,916 |
| deep | ancestor_at | host walk | - | 2.38 | 354,049 |
| deep | ancestor_at | host chain | - | 0.48 | 2,107,690 |
| deep | ancestor_at | host csr | - | 0.48 | 2,097,152 |
| deep | ancestor_at | host lift | - | 1.43 | 740,171 |
| deep | ancestor_at | circuit walk_runtime | 6.44 | 1144.89 | 867 |
| deep | ancestor_at | circuit chain_runtime | 7.87 | 647.78 | 1,488 |
| deep | ancestor_at | circuit csr_runtime | 5.96 | 248.19 | 3,937 |
| deep | ancestor_at | circuit lift_runtime | 5.96 | 166.65 | 5,623 |
| deep | is_ancestor | host walk | - | 1.91 | 380,608 |
| deep | is_ancestor | host interval | - | 0.48 | 2,227,064 |
| deep | is_ancestor | circuit walk_is_ancestor | 5.72 | 411.51 | 2,354 |
| deep | is_ancestor | circuit interval | 5.48 | 32.19 | 23,958 |
| flat | ancestor_at | host walk | - | 0.48 | 2,694,414 |
| flat | ancestor_at | host chain | - | 0.24 | 2,419,791 |
| flat | ancestor_at | host csr | - | 0.48 | 2,143,597 |
| flat | ancestor_at | host lift | - | 0.24 | 2,501,573 |
| flat | ancestor_at | circuit walk_runtime | 5.48 | 6.44 | 78,934 |
| flat | ancestor_at | circuit chain_runtime | 5.48 | 27.89 | 28,934 |
| flat | ancestor_at | circuit csr_runtime | 5.72 | 63.42 | 14,134 |
| flat | ancestor_at | circuit lift_runtime | 5.25 | 6.20 | 78,063 |
| flat | is_ancestor | host walk | - | 0.48 | 2,410,520 |
| flat | is_ancestor | host interval | - | 0.48 | 2,467,238 |
| flat | is_ancestor | circuit walk_is_ancestor | 5.48 | 5.72 | 82,102 |
| flat | is_ancestor | circuit interval | 5.72 | 34.57 | 24,018 |
| broom | ancestor_at | host walk | - | 0.48 | 1,576,806 |
| broom | ancestor_at | host chain | - | 0.48 | 2,056,031 |
| broom | ancestor_at | host csr | - | 0.48 | 2,351,946 |
| broom | ancestor_at | host lift | - | 1.67 | 685,717 |
| broom | ancestor_at | circuit walk_runtime | 6.44 | 1142.74 | 873 |
| broom | ancestor_at | circuit chain_runtime | 6.91 | 537.63 | 1,829 |
| broom | ancestor_at | circuit csr_runtime | 5.72 | 65.80 | 13,755 |
| broom | ancestor_at | circuit lift_runtime | 5.96 | 167.61 | 5,609 |
| broom | is_ancestor | host walk | - | 0.48 | 2,111,227 |
| broom | is_ancestor | host interval | - | 0.48 | 2,180,747 |
| broom | is_ancestor | circuit walk_is_ancestor | 5.96 | 421.29 | 2,352 |
| broom | is_ancestor | circuit interval | 5.25 | 31.71 | 25,181 |
| nearmax | ancestor_at | host walk | - | 3.81 | 252,567 |
| nearmax | ancestor_at | host chain | - | 0.48 | 2,066,160 |
| nearmax | ancestor_at | host csr | - | 0.48 | 1,702,694 |
| nearmax | ancestor_at | host lift | - | 1.43 | 706,112 |
| nearmax | ancestor_at | circuit walk_runtime | 6.44 | 1123.67 | 748 |
| nearmax | ancestor_at | circuit chain_runtime | 6.44 | 514.03 | 1,483 |
| nearmax | ancestor_at | circuit csr_runtime | 7.15 | 645.64 | 1,529 |
| nearmax | ancestor_at | circuit lift_runtime | 5.96 | 165.94 | 5,584 |
| nearmax | is_ancestor | host walk | - | 6.20 | 200,110 |
| nearmax | is_ancestor | host interval | - | 0.48 | 2,392,189 |
| nearmax | is_ancestor | circuit walk_is_ancestor | 6.20 | 432.25 | 2,303 |
| nearmax | is_ancestor | circuit interval | 5.25 | 31.23 | 25,578 |

The Prolog evaluator stores tables as lists, and `index_read` uses
`nth0/3`, so each read costs time proportional to its index. That is why
`chain_runtime` on `deep` (a 98k-entry table) is slower than
`lift_runtime`, even though it does one read instead of six. It is a
property of the reference evaluator, not of the chain strategy.

### Warm latency: NumPy evaluator (`benchmarks/wam_circuit_ancestry_numpy.py`)

| Forest | Strategy | Ops | SSA depth | Prep µs | Eval µs | Batch q/s | Mismatches |
|---|---|---:|---:|---:|---:|---:|---:|
| wide | walk_runtime | 74 | 38 | 1.84 | 148.02 | 6,286 | 0 |
| wide | chain_runtime | 5 | 5 | 1.39 | 11.66 | 68,468 | 0 |
| wide | csr_runtime | 9 | 8 | 1.45 | 19.91 | 43,726 | 0 |
| wide | lift_runtime | 30 | 14 | 1.58 | 63.77 | 14,950 | 0 |
| wide | walk_is_ancestor | 13 | 13 | 1.42 | 49.15 | 22,713 | 0 |
| wide | interval | 4 | 2 | 1.33 | 10.68 | 80,084 | 0 |
| deep | walk_runtime | 290 | 146 | 2.99 | 591.96 | 1,651 | 0 |
| deep | chain_runtime | 5 | 5 | 1.39 | 11.61 | 73,345 | 0 |
| deep | csr_runtime | 9 | 8 | 1.39 | 19.55 | 44,054 | 0 |
| deep | lift_runtime | 44 | 20 | 1.69 | 92.54 | 10,033 | 0 |
| deep | walk_is_ancestor | 49 | 49 | 1.78 | 179.94 | 6,509 | 0 |
| deep | interval | 4 | 2 | 1.35 | 10.80 | 79,327 | 0 |
| flat | walk_runtime | 2 | 2 | 1.29 | 4.96 | 145,669 | 0 |
| flat | chain_runtime | 5 | 5 | 1.31 | 11.09 | 71,782 | 0 |
| flat | csr_runtime | 9 | 8 | 1.38 | 19.01 | 46,263 | 0 |
| flat | lift_runtime | 2 | 2 | 1.29 | 5.00 | 143,947 | 0 |
| flat | walk_is_ancestor | 1 | 1 | 1.31 | 5.39 | 140,240 | 0 |
| flat | interval | 4 | 2 | 1.31 | 10.60 | 80,546 | 0 |
| broom | walk_runtime | 290 | 146 | 3.10 | 606.37 | 1,606 | 0 |
| broom | chain_runtime | 5 | 5 | 1.39 | 11.61 | 70,646 | 0 |
| broom | csr_runtime | 9 | 8 | 1.46 | 20.00 | 43,994 | 0 |
| broom | lift_runtime | 44 | 20 | 1.71 | 93.68 | 9,971 | 0 |
| broom | walk_is_ancestor | 49 | 49 | 1.83 | 185.33 | 6,425 | 0 |
| broom | interval | 4 | 2 | 1.39 | 11.13 | 72,309 | 0 |
| nearmax | walk_runtime | 290 | 146 | 3.07 | 602.08 | 1,668 | 0 |
| nearmax | chain_runtime | 5 | 5 | 1.37 | 11.65 | 73,221 | 0 |
| nearmax | csr_runtime | 9 | 8 | 1.39 | 19.76 | 44,471 | 0 |
| nearmax | lift_runtime | 44 | 20 | 1.70 | 94.39 | 10,246 | 0 |
| nearmax | walk_is_ancestor | 49 | 49 | 1.79 | 183.83 | 5,857 | 0 |
| nearmax | interval | 4 | 2 | 1.35 | 10.82 | 77,199 | 0 |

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
  - The padded chain table gives constant depth (5 at runtime, 2 for a
    fixed hop), at a cost of (N+1)(D+1) entries.
  - The CSR chain table also gives constant depth (8 at runtime, 7 for a
    fixed hop, 2 dependent reads), at a cost of 2N + 2 + Σ depth entries.
  - Binary lifting costs L dependent reads (3L + 2 lowered depth) with
    L(N+1) entries.
  - The walk costs D reads (3D + 2).

  For `deep` that is 5 (padded) vs. 8 (CSR) vs. 20 vs. 146.
- **Which to use for `ancestor_at`:**
  - *Padded chain table* when (N+1)(D+1) fits in memory and in the 2^24
    exact address range, and depths are fairly even (like `nearmax`, where
    CSR saves only 2%). It has the lowest depth.
  - *CSR chain table* when depths are uneven, so the mean depth is well
    below D (like `broom`, 7% of the padded size, or the uniform forests,
    54–66%), and three more levels of depth are affordable. It still grows
    with N × mean depth.
  - *Binary lifting* when even the packed chains are too large: L(N+1)
    entries grow with log D, for L dependent reads. A fixed hop makes
    lifting cheaper still: popcount(I) reads.
  - The parent, jump and interval tables stay dense. Each has one entry per
    node (per level, for the jumps), so there is no padding for CSR to
    remove.
- **is_ancestor:** DFS intervals answer with depth 2 and one dependent
  read, whatever the depth, versus D reads for the walk. This holds only
  for trees with a principal parent. The labels cannot express secondary
  parents.
- **Speed on existing backends:**
  - Neither evaluator runs ops in parallel, and neither batches queries. So
    latency follows the op count (NumPy) or the table indices (Prolog), not
    the SSA depth, and batch throughput is close to 1/latency. On NumPy,
    CSR's 9 ops cost about 20 µs against 12 µs for the padded table's 5.
    On Prolog, `csr_runtime` is fast on `broom` (66 µs, a 5k-entry packed
    list) and slow on `nearmax` (646 µs, 94k entries), because `nth0/3`
    walks the list.
  - Pure Prolog lookups on the host tables are roughly 15–2500× faster
    than the same method run as an interpreted circuit.
  - These numbers measure the reference interpreters. They say nothing yet
    about a GPU or a batched lowering.
- **Not covered:** multi-parent graphs, cycles, visited sets, hop sums and
  `category_ancestor/4`, which stays the general kernel.

## Count-to-dot: shared ancestors and tree distance

This is step 1 of the order of work in
`docs/proposals/EXPECTED_TREE_DISTANCE_PROPOSAL.md` (§6, merged in #4448):
lower a declarative counting spec into an indicator dot product, with no
dense all-pairs table and no dense `V × V` ancestor matrix. No training is
involved.

**The spec** (`anc_spec_shared/4`, `anc_spec_depth/3`, `anc_spec_dist/4`),
with `anc/2` reflexive:

    shared(A, B) = #{X : anc(A, X), anc(B, X)}
    depth(A)     = #{X : anc(A, X)} − 1            (NONE: −1)
    dist(A, B)   = depth(A) + depth(B) − 2 (shared(A, B) − 1)

Count over a conjunction is a 0/1 dot product. With `M` the reflexive
ancestor matrix (its rows are the chain table), `shared = M[A] · M[B]`,
`#anc = M[A] · 1` and `dist = |M[A] − M[B]|²`. NONE has an empty row, so
it acts as a virtual super-root at depth −1: `dist(NONE, x) = depth(x) + 1`,
and nodes in different trees are `depth(A) + depth(B) + 2` apart.

**The lowering** (`anc_lower/4`, strategies `count_dot(Cnt)` and
`tree_dist(Cnt)`; inputs `q_node = A`, `q_anc = B`):

1. `#anc(x)` for each side: one read of a per-node `anc_count` column
   (`Cnt = table`), or the chain row sum `M[x] · 1` computed in the circuit
   from D+1 independent reads (`Cnt = rowsum`, no extra table).
2. For k = 0 … D, read the depth-k ancestor of each side from the chain
   table. #4446 stores chains nearest-first, so that is entry
   `#anc(x) − 1 − k`. For k ≥ #anc(x) the index is masked to 0 and the
   value to NONE (two `reglu` guards).
3. Count the equal, non-NONE pairs. In a tree, two depth-aligned chains
   agree from the root down to the LCA and never again, so the count is
   `depth(LCA) + 1 = M[A] · M[B]`.
4. `tree_dist` adds one affine: `#anc(A) + #anc(B) − 2 · shared`.

All reads in step 2 are independent, so the circuit has **2 dependent
reads and a constant SSA depth (9 with the count table, 12 with the row
sum), whatever D is**. The cost of depth is width: 2(D+1) reads at one
level.

**Parity.** `tests/test_wam_circuit_ancestry.pl` (34 tests; 9 new):
- the spec against the LCA formula and against BFS over the parent edges
  (NONE as the super-root), on every ordered pair of nodes 0..N of all
  eight test forests, including roots, NONE, different trees, the
  depth-zero forest and the single node;
- `shared = depth(LCA) + 1` on the same pairs;
- all four lowerings against the spec on every unordered pair of every
  test forest (both orders on `hand`), plus the host version;
- `anc_count` equals the chain row sum;
- only the chain table (plus `anc_count` for the table variant) is
  declared;
- reads = 2 + 2(D+1) (table) or 4(D+1) (row sum), dependent reads = 2,
  and SSA depth is the same for D = 0 … 8.

Two deliberate breaks fail the suite: dropping the value guard (9 failing
assertions) and reading entry `k` instead of `#anc(x) − 1 − k`, i.e.
comparing nearest-first chains as if they shared a prefix (55).

**Lowered circuits on the benchmark forests** (N = 2000):

| Forest | D | Strategy | Reads | Dependent reads | Ops | SSA depth | Width | Table entries | All-pairs (N+1)² |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| wide | 12 | count_dot(table) | 28 | 2 | 173 | 9 | 52 | 28,014 | 4,004,001 |
| wide | 12 | count_dot(rowsum) | 52 | 2 | 251 | 12 | 52 | 26,013 | 4,004,001 |
| deep | 48 | count_dot(table) | 100 | 2 | 641 | 9 | 196 | 100,050 | 4,004,001 |
| deep | 48 | count_dot(rowsum) | 196 | 2 | 935 | 12 | 196 | 98,049 | 4,004,001 |
| flat | 0 | count_dot(table) | 4 | 2 | 17 | 9 | 4 | 4,002 | 4,004,001 |
| flat | 0 | count_dot(rowsum) | 4 | 2 | 23 | 12 | 4 | 2,001 | 4,004,001 |

`tree_dist` has the same reads, ops, depth and width as `count_dot` (its
final affine replaces the copy to `out`). `broom` and `nearmax` (D = 48)
match `deep`. The chain table is (N+1)(D+1) entries, 2.5% of the
all-pairs table on `deep`. It still grows with D; a CSR-backed variant
(offsets give `#anc` for free) is a possible follow-up, not built here.

**Timings** (300 random node pairs per forest, NONE included; 0
mismatches everywhere):

| Forest | Host count-to-dot (shared) | Host LCA walk (dist) | NumPy eval, `count_dot(table)` | NumPy eval, `count_dot(rowsum)` |
|---|---:|---:|---:|---:|
| wide | 1.4 µs | 6.2 µs | 407 µs | 605 µs |
| deep | 5.5 µs | 19.8 µs | 1,528 µs | 2,273 µs |
| flat | 1.2 µs | 1.4 µs | 38 µs | 51 µs |
| broom | 1.2 µs | 2.2 µs | 1,482 µs | 2,209 µs |
| nearmax | 30.0 µs | 32.7 µs | 1,554 µs | 2,346 µs |

- The host version stops at the first mismatch, so it costs about
  depth(LCA) + 2 comparisons. The circuit always does all D + 1, because
  it has no early exit.
- The NumPy evaluator runs one op at a time, about 2.4 µs per op, so eval
  time tracks the op count, not the SSA depth. These are reference
  interpreter numbers: they show the circuit is exact and how wide it is.
  They say nothing about a batched or GPU lowering, where the 2(D+1)
  independent reads at one level are the point.
- The Prolog reference evaluator is not timed for count-to-dot. Its
  list-based `index_read` costs scale with the table length, so with
  2(D+1) reads into a 98k-entry chain table it would measure list walking.

**What this shows.** The counting spec compiles mechanically into a
fixed-depth exact circuit: count over a conjunction became an indicator
dot product over depth-aligned chain reads, checked against the spec on
every pair. The rule is applied by hand here: no compiler takes
`anc_spec_shared/4` in and produces these ops. Fuzzy combinations, the
expected-distance experiment and title-to-key training remain follow-ups.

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
