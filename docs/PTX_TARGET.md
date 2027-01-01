# Prolog on the GPU: UnifyWeaver's PTX target

[UnifyWeaver](../README.md) compiles logic programs into other execution models.
Its experimental NVIDIA GPU target can lower supported Prolog predicates to
**PTX (Parallel Thread Execution)**, NVIDIA's virtual instruction set for GPU
programs. It generates kernels from logic and arithmetic rather than requiring
those computations to be rewritten by hand in CUDA C++.

You do not need PyTorch to generate PTX or launch it through the CUDA driver.
CUDA C++ is another route to PTX. UnifyWeaver's direct CUDA path uses Python for
host orchestration and the CUDA driver bindings; it is not a Python-free
application or a replacement for an entire machine-learning framework. Where
framework integration is useful, the project also has PyTorch row operations
and a JAX custom-call path for tree distance.

## From a predicate to a kernel

For example, [this Prolog predicate](../examples/ptx_rows/near.pl) says whether
two nodes are within a given tree distance:

```prolog
near(A, B, K, T) :-
    tree_distance(A, B, D),
    ( D =< K -> T = 1 ; T = 0 ).
```

This is an excerpt, not a standalone program. The example also declares which
arguments are inputs and outputs, the node IDs, the tree tables and their
constraints. The distance is computed by a named kernel in a preceding launch;
the compiler lowers the comparison and conditional from `near/4`'s own clauses.

```text
Prolog clauses + modes + facts
            |
       classify and check loaded tables
            |
       Circuit IR (intermediate representation)
            |
       emit PTX row kernel
            |
       CUDA driver loads/JIT-compiles PTX
            |
       GPU: independent input rows in parallel
```

A row can return an answer, logical failure, an incomplete result, or an input
or arithmetic error. A bound being exhausted is not treated as logical failure.
See the [worked lowering example](design/PTX_LOWERING_GUIDE.md) for the actual
emitted PTX and commands to reproduce it without a GPU.

## Two kinds of GPU computation

- **Independent queries:** each thread handles one input row. Supported
  clause shapes include checked keyed fact lookups, arithmetic, conditionals,
  bounded recursion, aggregates and certain bounded lists. Larger kernels can
  use bounded loops rather than unrolling every step.
- **Whole-graph computation:** a different, specialized lowering recognizes
  tabled transitive closure and count predicates. It condenses cycles, propagates
  sets of reachable nodes with bit operations, counts the set bits, and can pick
  parents using those counts. A host-managed incremental variant updates the
  affected parts rather than starting over on each link edit.

## Current status (1 January 2027)

| Capability | Evidence and scope |
| --- | --- |
| Clause-to-PTX row kernels and bounded loops | CPU simulator, SWI-Prolog parity and recorded GPU checks for supported cases |
| Exact graph closure and parent selection | Recorded full English Wikipedia category-graph run on a GTX 1660 SUPER; 2,624,238 counts matched the CPU reference |
| Incremental link edits | Recorded card run; final counts and picks checked against a full recount and reference selection |
| Circuit IR / WAM-step PTX and real-valued circuit paths | Separate opt-in backends; see the [circuit status](WAM_CIRCUIT_STATUS.md) for tested boundaries |
| General Prolog backtracking, arbitrary recursion, automatic CPU/GPU partitioning, fully device-resident graph updates | Not general supported capabilities of this target |

For the full-graph case, the C++/GPU implementation took **4.13 seconds** from
links in host memory to counts in host memory in one run. The CPU-only reference
had a median of **4.8 seconds** over five runs. Those are comparable observations,
not a measured GPU speedup. In a separate incremental experiment, a single
link move took a median of **92 ms**, with some much slower edits. The incremental
algorithm itself matters, not just the choice of processor.

## Explore or reproduce

- [Examples and results](PTX_EXAMPLES_AND_RESULTS.md): start without a GPU,
  find real demonstrations and understand the measurements.
- [How Prolog lowers to PTX](design/PTX_LOWERING_GUIDE.md): compiler stages,
  emitted instructions, recursion, status and host/device responsibilities.
- [GPU execution tradeoffs](design/GPU_EXECUTION_TRADEOFFS.md): when to unroll,
  loop or use several launches.

The goal is to make more logic expressible as specialized GPU programs while
keeping explicit computational bounds and checking results against independent
references. It is not a claim that arbitrary Prolog or every workload runs
faster on a GPU.
