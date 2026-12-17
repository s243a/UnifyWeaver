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
- with a CUDA build of JAX, the #4469 integer arm on the same GPU.

The script prints `PTX_TREE_DISTANCE_GPU PASS n/n` on success.

## Not in this slice

- The circuit comes from a builder for this one predicate shape. Compiling
  arbitrary predicate bodies to Circuit IR comes later.
- There is no `torch.library.custom_op` registration yet; the op is an
  `autograd.Function`, so `torch.compile` doesn't see it as one node.
- `gradient(by(...))`, `gradient(generated)`, `params(learnable)` and JAX
  are not in this slice. The declaration refuses the first three by name.
