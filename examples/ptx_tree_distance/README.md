# First PTX predicate: exact tree distance as a PyTorch op

This is the first slice of
[PTX_PREDICATES_PROPOSAL.md](../../docs/proposals/PTX_PREDICATES_PROPOSAL.md).
`tree_distance(A, B, D)` is declared in Prolog with `ptx_predicate/2`,
compiled through the Circuit IR to one PTX **row kernel**, and called from
PyTorch as an op with `params(frozen)` and `gradient(stop)`. The data is
synthetic.

- [`tree_distance_decl.pl`](tree_distance_decl.pl) holds the declaration and
  a small `parent/2` tree.
- `src/unifyweaver/targets/ptx_predicate.pl` validates declarations, and
  `scripts/ptx_predicate_export.pl` exports one, with its table facts, as JSON.
- `src/unifyweaver/targets/wam_circuit_py/ptx_tree_distance.py` builds the
  circuit, emits the row kernel and wraps it as the op.
- `src/unifyweaver/targets/wam_circuit_py/ptx_codegen.py` gains
  `emit_row_ptx`: one thread per row, inputs and outputs as row-major
  columns, tables shared by every row and read-only, and per-row status
  written on the GPU.

## How it computes the distance

1. **IDs are checked before any table read.** An unknown ID (0, beyond `n`,
   negative, not an exact integer, beyond ±2^24) is replaced by node 1 for
   every read. The row reports `bad = 1` (`a` unknown) or `bad = 2` (`b`
   unknown) and `dist = 0`, like the integer arm of #4469.
2. **The LCA depth comes from path agreement.** Each node has a root-first
   path row of `max_depth + 1` IDs, padded with zeros. The number of columns
   where both rows hold the same non-zero ID is the LCA depth plus one.
3. `dist = depth[a] + depth[b] − 2·lca_depth`, in exact integers.

`max_depth` bounds each node's depth, not the sum of the two walks, so a
distance can reach `2·max_depth`. Preparing a tree with a deeper node is an
error.

**Size limit.** The PTX op computes in float32, which holds integers
exactly only up to 2^24. Two checks follow from that. IDs must be at most
2^24. Row offsets into the `paths` table reach `n·(max_depth + 1)`, so that
must also stay within 2^24, and this is the limit that binds first. At
`max_depth` 64 the op takes at most 258,111 nodes
(`ptx_tree_distance.max_nodes`). A larger tree is refused when the op is
built, before any launch. The PyTorch versions below index in int64 and
have no such limit. Integer offsets in the kernel would lift it. The
proposal addendum covers declaring the ID type and range so that the
compiler can choose the offset width.

## The same circuit from `wam_circuit_ancestry.pl`

Main already lowers tree distance to Circuit IR in
`src/unifyweaver/targets/wam_circuit_ancestry.pl` (`tree_dist(table)`:
count-to-dot over a nearest-first chain table and per-node ancestor
counts). `anc_lower_rows/4` puts that lowering on this op's row interface
(inputs `a` and `b`, outputs `dist` and `bad`). It adds the same ID checks
in front: an unknown ID reads as NONE, the module's absorbing row, and
the row reports `bad`. `scripts/anc_tree_dist_row_case.pl` exports it as
a circuit case, and `TreeDistanceOp(..., lowering="ancestry")` runs it
through the same row kernel.

It gives the builder's answers, and SWI's, on every pair of the test
trees, including unknown IDs and the depth-64 pair. A taint check shows
that no table read uses a raw ID. It also assembles for `sm_75` and
`sm_86`. Its chain width is the tree's actual depth + 1, not the declared
bound. On a 255-node binary tree at `max_depth(64)` that gives 117 ops and
2,304 table entries, against the builder's 344 ops and 16,830 entries. At
the same width the builder is smaller (64 ops against 117 at depth 8),
because the module reads the nearest-first chain at an offset of
`#anc - 1 - k` with masking. The builder stays the default until a GPU
run confirms parity there too. The proposal addendum describes dropping
the builder after that.

## A second version: dot products of ancestor rows

Each node's ancestor row marks every ancestor, the node included. For two
nodes, the dot product of their rows counts their common ancestors, which
is `depth(LCA) + 1`. So:

    dist(a, b) = depth(a) + depth(b) − 2·(row(a)·row(b) − 1)

`src/unifyweaver/targets/wam_circuit_py/tree_distance_dot.py` has two forms
of that, as plain PyTorch:

- **Dense** (`AncestorDotDistance`): the `N × N` ancestor matrix `M`. A batch
  of pairs gathers row pairs, in chunks; all pairs of a node set `S` is one
  matrix product, `M[S]·M[S]ᵀ`. Memory is `N²` entries, about 1 GB at
  `N = 16383` in float32. Each pair costs `O(N)`, although a row has at
  most `max_depth + 1` ones.
- **Sparse, padded** (`AncestorListDistance`): each row is the node's
  root-first ancestor list, padded to `max_depth + 1`. An ancestor sits at
  the column equal to its depth, so the dot product of two indicator rows is
  the number of columns where the two lists agree on a non-zero ID. Memory
  is `N·(max_depth + 1)`, and a pair costs `O(max_depth)`.

The PTX row kernel already computes this sparse dot product, one pair per
thread. So the comparison is between the same arithmetic as one fused PTX
kernel and as PyTorch tensor ops, plus the dense matrix product for
all-pairs work.

All three versions check IDs before any read, give identical answers
(tested against SWI and each other, including the depth-64 pair at 128),
and stop gradients. None of them is compiled from the WAM. This is a test
of PTX against PyTorch, not of WAM to PTX.

To time them on the GPU:

```bash
python3 benchmarks/ptx_tree_distance/compare_versions.py --device cuda --json tree_distance_versions.json
```

It checks that every version gives the same `dist` and `bad` on every timed
batch, and that each all-pairs grid matches the padded-list version, and it
prints `MISMATCH` if one doesn't. `--dense-limit-mb` (default 1500) skips the
dense matrix when it would be too big for the card.

On CPU (4 cores, torch 2.16, no GPU; `--iters 3`), every version agreed on
every batch, up to 1,048,576 pairs and the full 4096 × 4096 grid. Pairs per
second, at 1,048,576 random pairs:

| n | padded list | dense, per pair | JAX integer arm (#4469) | dense all-pairs, K = 1024 |
|---|---|---|---|---|
| 255 | 4.1M | 1.5M | 9.4M | — |
| 4,095 | 3.5M | 0.10M | 11.4M | 55M |
| 16,383 | 3.6M | 0.026M | 10.3M | 12M |

(Random trees, deepest node at the bound of 64. The PTX version runs on
CPU only through the simulator, at about 1,000 pairs/s; that path is for
correctness, not speed.)

On CPU, the dense per-pair form slows down as `n` grows, because each pair
reads two full rows. The padded list and the integer arm cost
`O(max_depth)` a pair, so their speed doesn't depend on `n`. All pairs of a
node set by matrix product is the fastest per pair. These are CPU numbers,
and the GPU run is the comparison that matters for the PTX kernel.

For CPU against GPU on one machine (GTX 1660 SUPER), with the crossover
batch size, the GPU's fixed costs and a plot, see
[CPU_VS_GPU.md](CPU_VS_GPU.md).

## Running

From the repo root. Export the declaration:

```bash
swipl scripts/ptx_predicate_export.pl -- examples/ptx_tree_distance/tree_distance_decl.pl tree_distance/3
```

Run the CPU tests. On a CPU tensor the op runs the same instructions on
the PTX-semantics simulator:

```bash
python3 tests/test_ptx_tree_distance.py
```

Run the GPU checks on a CUDA machine (written for a GTX 1660 SUPER):

```bash
pip install numpy torch cuda-python
python3 examples/ptx_tree_distance/gpu_check.py
```

The GPU checks cover:
- parity with SWI, including unknown IDs;
- identical results on a non-default stream;
- no host synchronisation inside the op (`sync_debug_mode("error")`), with
  status kept on the GPU;
- the depth-64 case, distance 128;
- the gradient stop;
- with a CUDA build of JAX, the #4469 integer arm on the same GPU;
- the `wam_circuit_ancestry.pl` lowering giving the builder's answers on the GPU.

The script prints `PTX_TREE_DISTANCE_GPU PASS n/n` on success.

## From JAX: the same kernel through XLA FFI

`src/unifyweaver/targets/wam_circuit_py/ptx_tree_distance_jax.py` runs the
same PTX row kernels as a JAX op. Every lowering is built by the same
`build_kernel_source` as the PyTorch op. The launch is an XLA FFI custom
call: `ptx_ffi/ptx_row_kernel_ffi.cc` loads the PTX with the CUDA driver API
in the stream's context and launches it on the stream XLA gives the call.
So it runs inside `jax.jit` with no host round trip.

```python
op = TreeDistanceJax(parents, max_depth=64)       # or lowering="ancestry"
dist, bad, status = op(ids)                        # ids: [batch, 2] integer
dist, bad, status = jax.jit(op.apply)(op.tables, op.put_ids(ids))
```

Inside a larger `jax.jit`, use `op.apply(tables, ids)` so the table is an
argument and not a constant compiled into the program. Outputs match the
PyTorch op. The IDs pass through `lax.stop_gradient`, so
gradients stop at the op. The op is CUDA only: with CPU-only JAX the call
raises a `RuntimeError`.

**What is checked before a launch:**
- **Host IDs** (lists, NumPy arrays) must be integers that fit int32.
  Anything else raises before JAX sees it, so with `jax_enable_x64` off an
  ID like `2**32 + 1` can't wrap to node 1.
- **A declared range** is optional: `id_range=(low, high)`. A host ID outside
  it raises too. Without one, any int32 ID is accepted. The loaded tree's
  `1..n` is not used as a range.
- **An accepted ID that names no node** is a `bad` row (1 for `a`, 2 for
  `b`). The other rows of the batch keep their distances.
- **Under `jax.jit`**, pass host IDs through `op.put_ids(ids)`. JAX converts
  a jitted function's arguments before the op runs, and that conversion wraps.
- **IDs already in a JAX array are past the host validation boundary.**
  Neither int32 fit nor `id_range` is checked on them, and an ID that wrapped
  in an earlier conversion can't be detected. An unknown ID is still a `bad`
  row. Callers who convert IDs themselves must check them first.
- **The table** must have the shape the lowering declares
  (`op.table_layout`). Only the shape is checked, not the contents.

The handler is compiled on first use with the host C++ compiler, against
`jax.ffi.include_dir()` and `cuda.h` (`CUDA_HOME`, else `/usr/local/cuda`).
It is cached under `~/.cache/unifyweaver/ptx_ffi`. Nothing else needs
installing beyond JAX with CUDA.

`tests/test_ptx_tree_distance_jax.py` (skipped without a JAX GPU) checks
every lowering (builder, ancestry, bsearch):
- **SWI:** every answer equals SWI's on the declared tree (every ordered
  pair, unknown IDs included) and on 4,475 rows of a 255-node tree.
- **PyTorch op:** the same rows give identical results, when torch with
  CUDA is in the same process.
- **Depth 64:** the depth-64 pair gives 128.
- **jit:** results are identical under `jax.jit`. The compiled program
  holds one custom call and no host callback, and it runs with transfers
  disallowed.
- **Gradient stop**, empty batches and bad inputs.
- **Mixed batches:** unknown IDs report `bad` and the valid rows keep their
  distances, from host IDs and from `put_ids` under `jax.jit`.
- **Boundary checks**, which also run on CPU-only JAX: bad host IDs (with
  x64 off) and wrong-sized tables raise before the launch.
- **CPU-only JAX** gives a clear error.

**Timing against the JAX integer path (#4469) on the same GPU.**
`benchmarks/ptx_tree_distance/jax_ffi_timing.py` times the three FFI
lowerings and #4469's jitted `integer_batch`, three ways:
- **End to end:** IDs from the host, results back.
- **Resident:** IDs already on the GPU, one jitted call.
- **Device:** 20 dependent calls inside one jitted program, divided by
  20. Dispatch is paid once, so this approximates the kernel time; it is
  not a profiler measurement.

The full results are in `jax_ffi_timing.json`. At 1,048,576 pairs, device
time in ms (GTX 1660 SUPER, JAX 0.6.2, `max_depth` 64):

| tree | nodes | FFI builder | FFI ancestry | FFI bsearch | JAX integer (#4469) |
|---|---|---|---|---|---|
| binary | 255 | 3.33 | 1.28 | **0.36** | 1.59 |
| random | 255 | 3.16 | 2.04 | **0.37** | 1.57 |
| binary | 16,383 | 24.2 | 1.87 | **0.70** | 2.49 |
| random | 16,383 | 24.5 | 16.2 | 2.58 | **2.47** |

Up to 1,024 pairs, every version is about 0.07–0.13 ms on the device and
0.6–0.8 ms end to end, so launch and copies dominate. One machine, one run,
neither side tuned.

### Why the circuit kernels lost to JAX, and the `bsearch` lowering

Both sides run PTX on the GPU: XLA compiles #4469's `integer_batch` to
PTX too. So the gap comes from the method, not the language.

- **What JAX computes.** It gathers both nodes' whole root-first path rows
  and takes `max(where(row_a == row_b, row_a, 0))`, the deepest shared
  ancestor. That is 65 columns per row at `max_depth` 64. XLA emits this as
  a row reduction (256 threads per block, warp shuffles). A warp's lanes
  read neighbouring columns of a row together, so the loads are coalesced.
  Its time hardly depends on depth: about 2.5 ms at 16,383 nodes on both
  the shallow and the deep tree.
- **Where the circuit kernels lose: memory access.** One thread handles one
  pair and reads every column of both rows as separate scalar 4-byte loads:
  134 `ld.global.f32` per pair in the builder's PTX. Each load comes with a
  float-to-int conversion and a bounds check. Within a warp, the 32 threads
  read 32 unrelated rows, so every load instruction touches 32 cache lines.
  At 16,383 nodes the table is about 4.3 MB, larger than the card's 1.5 MB
  L2 cache, and the builder takes about 24 ms on both 16,383-node trees. At
  255 nodes the table fits in cache, and the builder takes about 3 ms.
  - **Not divergence:** the kernels are straight-line code.
  - **Not walk length:** every pair reads all 65 columns, whatever its
    depth.
  - The ancestry lowering pads rows only to the tree's real depth (14
    columns on the binary trees), so it is fast there. It reads all 65 on
    the deep random tree.
- **`bsearch`: a better method, not just better loads.** Two root-first
  rows agree at depth `k` exactly when the nodes share their depth-`k`
  ancestor, and then they agree at every depth above it. So the LCA depth
  is the largest `k <= min(depth a, depth b)` where the rows agree, and a
  binary search finds it in about `log2(depth)` probe pairs. That is about
  7 pairs of loads at depth 64, instead of 130 loads, with rows padded only
  to the real depth. `ptx_tree_distance_bsearch.py` writes this kernel
  directly in PTX. It keeps the row-kernel interface, so the PyTorch op and
  the JAX op both run it (`lowering="bsearch"`, opt-in; builder and
  ancestry are unchanged).
- **Results.** It is 3.5–4.4× faster than the JAX integer path on three of
  the four trees. On the deep random 16,383-node tree it ties (2.58 vs
  2.47 ms). There, each probe is a scattered load into a table larger than
  L2, so the kernel waits on memory latency, while JAX's coalesced row reads
  use full bandwidth.

`bsearch` has no CPU simulator, because it is not built from a circuit. On a
CPU tensor the PyTorch op refuses it. `tests/test_ptx_tree_distance.py`
checks its tables and search in Python against full path rows, and that its
PTX assembles. The GPU tests check it against SWI, against the other
lowerings and against the PyTorch op.

**Defaults.** For JAX jobs, plain jitted JAX (#4469) stays the default. It
needs no compiled handler, and it is close to the best kernel everywhere.
The PTX ops, and `bsearch` among them, are opt-in. Device time here
approximates kernel time; it is not a profiler measurement.

## Not in this slice

- The circuit comes from a builder for this one predicate shape. Compiling
  arbitrary predicate bodies to Circuit IR comes later.
- There is no `torch.library.custom_op` registration yet; the op is an
  `autograd.Function`, so `torch.compile` doesn't see it as one node.
- `gradient(by(...))`, `gradient(generated)` and `params(learnable)` are
  not in this slice. The declaration refuses them by name.
