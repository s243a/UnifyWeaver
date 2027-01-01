# UnifyWeaver PTX examples and measured results

[PTX target overview](PTX_TARGET.md) · [Lowering guide](design/PTX_LOWERING_GUIDE.md)

The examples below distinguish simulated execution, recorded hardware
observations and work still to be done. This index describes evidence available
on main as of 1 January 2027; it does not report a new GPU benchmark.

## Start with the compiler, without a GPU

Use the [worked lowering example](design/PTX_LOWERING_GUIDE.md#2-a-concrete-row-example)
to see Prolog clauses generate PTX and compare a simulated result with SWI.
From the repository root, with SWI-Prolog 9.x, Python 3 and NumPy installed.
No GPU, PyTorch or JAX is required for these CPU checks:

```bash
swipl -q -g run_tests -t halt tests/test_ptx_row_lower.pl
python3 -m unittest tests/test_ptx_rows.py -v
```

These are the project's existing row-lowering and simulation tests. Refer to
[the row examples README](../examples/ptx_rows/README.md) for prerequisites,
fixtures and the real-device test. `ptxas` checks are conditional on assembler
availability; CPU simulation is not a CUDA execution test.

## Launch generated PTX without PyTorch

The [direct CUDA smoke test](../benchmarks/wam_circuit_ptx/README.md#start-here-cuda-smoke-test)
is intentionally small and uses synthetic circuits; it does not require
SWI-Prolog, PyTorch or JAX. With NumPy, `cuda-python` and a compatible NVIDIA
driver/device installed, run the following from the repository root:

```bash
python3 benchmarks/wam_circuit_ptx/cuda_smoke.py
```

It generates PTX, loads and executes it through the CUDA driver, and compares
against the PTX-semantics simulator and a NumPy reference. The default target
is `sm_75` (the GTX 1660 SUPER); choose the appropriate `--target` for another
compatible architecture. On a machine without CUDA, the same script has a
`--dry-run-sim` option, which tests simulation only. The
[WAM circuit status](WAM_CIRCUIT_STATUS.md) records a 31/31 GTX 1660 SUPER smoke
result; it also distinguishes that result from full WAM-step GPU parity,
which is unfinished there. The original benchmark README predates the smoke
run recorded in the status document.

## Application examples

| Example | What it demonstrates | Evidence |
| --- | --- | --- |
| [Tree distance](../examples/ptx_tree_distance/README.md) | A named GPU operation exposed from Prolog, with builder, ancestry-derived and binary-search variants | SWI comparisons and recorded GPU parity/timings; [CPU/GPU details](../examples/ptx_tree_distance/CPU_VS_GPU.md) |
| [Row kernels](../examples/ptx_rows/README.md) | Supported clause bodies, bounded recursion, aggregate and list processing | SWI oracle, simulator and recorded GTX 1660 SUPER checks |
| [Wikipedia category neighbours](../examples/ptx_category_neighbours/README.md) | Closest/shared parents and relatedness using bounded lists and other lowerings | Real English and Simple English graph slices; outputs checked against references; approximation/cap behavior documented |
| [Full graph closure and parent selection](proposals/PTX_CLOSURE_SWEEP_DESIGN.md) | Specialized set propagation over all categories, counts and picks | One full GPU run per recorded version, compared to independent counts and expected picks |
| [Incremental graph updates](proposals/PTX_SWEEP_DIFFS_DESIGN.md) | Reuse kernels and persistent device tables as links change | One recorded run with small-graph parity and full-graph final-state verification |
| [Real circuit backend](../benchmarks/wam_circuit_real_ptx/README.md) | Separate real arithmetic such as exp/log and accuracy/status checks | CPU simulator and device-check procedure; see [circuit status](WAM_CIRCUIT_STATUS.md) and the results cited there for actual tested coverage |

## Full English Wikipedia category graph

The closure example works over a recorded snapshot of the English category
graph (2,624,238 nodes, including isolated ones; roughly 9.9 million links),
including cycles. It counts distinct reachable descendants outside a node's
own strongly connected component, then picks parents under the declared rules.
See [`span.pl`](../examples/ptx_category_neighbours/span.pl),
[`closest.pl`](../examples/ptx_category_neighbours/closest.pl),
[the design and complete results](proposals/PTX_CLOSURE_SWEEP_DESIGN.md#9-preparing-the-graph-in-c),
and [raw GPU receipts](../examples/ptx_category_neighbours/results/gpu_closure_sweep.jsonl).

| Measurement | Time | Scope |
| --- | ---: | --- |
| CPU-only exact counts | 4.8 s | Median of five, eight threads, counts only |
| C++ preparation + GPU, counts on card | 4.09 s | One run, links already in host memory |
| C++ preparation + GPU, counts in host memory | 4.13 s | Same run, includes count readback |
| That run, counts and picks in the host workflow | 4.14 s | Same run |
| That run, input file to counts and picks | 13.82 s | Includes reading the file; not the in-memory timing |

The observed full result matched the reference counts hash and the previously
checked picks hash; independent layout and gather certificates held. The
recorded 4.13 s excludes the C++ library build (1.12 s) and post-timing
certificates (5.2 s), reported separately in the design. It is close to the CPU timing in
magnitude, but comparing one GPU observation to a five-run CPU median does not
establish a speedup. Driver/device, host preparation, data movement and the
scope of the timer all matter.

## Incremental link updates

The link-update implementation was checked in one run at `21fe166f` on a GTX
1660 SUPER (6 GB, WSL2), with 60 small graphs and 300 small-graph updates, and
218 synthetic update batches over the full English snapshot. A single-move
batch had the following latency distribution:

| Statistic | Time |
| --- | ---: |
| Median | 92 ms |
| 90% within | 128 ms |
| Slowest | 3,479 ms |

There were 200 single-move batches, ten batches of ten moves, five of one
hundred moves and three of one thousand moves (the last category limited to
moves with at most 512 descendants at the start). Two of the hundred-move
batches triggered full recounts. The final full-graph counts matched the
recount, and the facts/picks matched the independent replay/reference. The
full-graph answers were checked after the last update, not after every update.
See [the complete timing table and limitations](proposals/PTX_SWEEP_DIFFS_DESIGN.md#8-results-on-the-card)
and [the receipt](../examples/ptx_category_neighbours/results/gpu_sweep_diffs.jsonl).

This is a result for an **incremental algorithm**, not a measurement of the
GPU's advantage over a CPU implementation of that same incremental algorithm.
It is neither a latency guarantee nor an experiment using live Wikipedia edits.

## Further work and reproduction boundaries

The graph sweep's watched `small`/`full` runner and incremental runner are
intentionally guarded. Follow the linked design documents and script help;
large runs need the known data snapshot, sufficient memory, a compatible
CUDA device, the appropriate compiler/toolchain and a fresh output location.
Do not interpret a missing run, `incomplete`, a simulator rehearsal or an
estimated time as a hardware pass.

Work in progress includes compiled preparation for incremental searches,
a matched CPU-only incremental implementation, changed-only parent selection,
a declarative CPU/device placement plan, and later moving more graph update
work onto the GPU. These are not presented here as completed or benchmarked.
