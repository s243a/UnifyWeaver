# Proposal: Prolog predicates compiled to PTX, used inside PyTorch or JAX

Status: proposal, docs only. Nothing here is implemented yet. Revised after review: parameters and gradients are now separate settings, each gradient predicate is labelled exact or surrogate, the first slice is narrower, and the stream and buffer interface is spelled out.

It builds on:
- the opt-in PTX backend in #4493 (`ptx_codegen.py`, `ptx_backend.py`). Its CUDA smoke test passed 31/31 on a GTX 1660 SUPER;
- the PyTorch Circuit IR backend (#4491);
- [WAM_CIRCUIT_IR_PROPOSAL.md](WAM_CIRCUIT_IR_PROPOSAL.md), which covers `param(Out, Init, frozen|learnable)` and statistical gradients;
- [DECLARATIVE_TRAINED_MODELS_PROPOSAL.md](DECLARATIVE_TRAINED_MODELS_PROPOSAL.md), which covers declared contracts, frozen experts, and PyTorch code generated from the declaration.

## 1. The idea

Declare in Prolog that a predicate compiles to one PTX kernel. Then call it as an op inside a PyTorch or JAX program, on device tensors, with no round trip to the host. The declaration also says how the op takes part in training, using two settings that are easy to confuse and are kept apart here:

- **Parameters:** does the op hold values the optimizer may change (`params(frozen)` or `params(learnable)`)?
- **Gradient:** does anything flow back *through* the op to its inputs (`gradient(stop)` or `gradient(by(...))`)?

They are independent. A fixed solver has frozen parameters, but it can still pass gradients back to its inputs. A **frozen system** in the everyday sense, one that runs outside the optimization loop, is `params(frozen)` together with `gradient(stop)`, and that is the default and the likely common case. When a gradient is wanted, it is usually **declared separately**: for example the statistical derivative proposed for the WAM, which no autodiff would produce.

What #4493 already gives us:
- a lowering from Circuit IR to a fused PTX kernel: one straight-line circuit step, with one GPU thread per state of a batch;
- exact mode (±2^24 integers);
- a first-error report that matches the reference evaluator's message;
- a driver-API loader, and a CPU simulator of the same instructions.

What #4493 does *not* give us, and this proposal must add:
- a per-row tensor interface on memory the caller owns;
- launching on the caller's stream;
- the declaration itself;
- the gradient settings.

## 2. What can be declared

A predicate qualifies when, for each input row, it computes a fixed number of outputs without backtracking into the caller. Under the same kind of contract as the candidate contract in the trained-models proposal:

1. **One answer per row.** A row with no answer, or more than one, is not silently dropped or duplicated. It is reported per row (§5).
2. **Fixed shapes.** The inputs and outputs are a fixed list of scalars per row. Lists of unbounded length are out of scope.
3. **A straight-line step.** #4493 emits one straight-line circuit step, not an iterative solver and not a general floating-point kernel. A bounded recursion qualifies once it's unrolled to a declared bound, as tree distance does in §8. An iterative numerical solve doesn't, for example the leaky Laplacian behind the re-ranker. That is a separate, later slice with its own kernel design.
4. **Exact mode first.** Values are integers within ±2^24, carried in float32, exactly as in the Circuit IR's A4/A13 contract. A smoothed, real-valued mode comes later.

There are two lowering routes:

- **Direct (preferred).** Arithmetic, comparisons and table lookups lower straight to Circuit IR primitives (`affine`, `reglu`, `boolean`, `index_read`, `param`). This gives small kernels.
- **Through the WAM circuit.** Any predicate the WAM compiles can run as repeated WAM-step circuits. This is general but heavy: a full machine step is thousands of ops, and a launch per step. It's the fallback.

## 3. The declaration

```prolog
:- ptx_predicate(tree_distance/3, [
       inputs([a-node, b-node]),      % one row = (A, B), known node IDs
       outputs([dist-int]),
       tables([parent/2, depth/2]),   % resident device tables, uploaded once
       bound(max_depth(64)),          % the unrolling bound (§2, item 3)
       target(sm_75),                 % GTX 1660 SUPER; a parameter
       params(frozen),                % the default
       gradient(stop)                 % the default
   ]).
```

- `inputs` and `outputs` fix the column order of the tensors.
- `tables` lists the fact predicates the kernel reads. They become resident device tables.
- `bound` gives the unrolling bound for bounded recursion. A row that would exceed it reports `incomplete` instead of a wrong answer.
- `target`, and an optional `ptx_version`, are passed through to the code generator.
- `params` and `gradient` are the two independent settings of §4.

## 4. Parameters and gradients

### 4.1 `params(frozen | learnable)`

This says whether the op holds values the optimizer may change: `param(_, _, learnable)` in the circuit, or the contents of a table. The first slice supports only `params(frozen)`. Learnable parameters need gradients with respect to the parameters, which are declared the same way as in §4.3, with parameter outputs.

### 4.2 `gradient(stop)`: nothing flows through the op (the default)

The op passes no gradient to its inputs, whatever its parameters are. This is an explicit stop at the wrapper boundary, not "no autograd formula", which some code paths read as "not differentiable yet":

- **PyTorch:** the wrapper detaches the inputs before the launch (`x.detach()`), and runs the launch inside a `torch.autograd.Function` whose `forward` calls `ctx.mark_non_differentiable(*outputs)`. Autograd therefore records nothing for the op, saves no inputs, and gives the outputs `requires_grad=False`.
- **JAX:** the op's inputs go through `jax.lax.stop_gradient` before the call, so gradients stop at the op.

A stopped op can sit in the middle of a model. Layers after it still train on its outputs; layers before it get nothing back through it.

### 4.3 `gradient(by(G, wrt(Inputs), Kind))`: an explicit backward rule

The backward pass is a separate predicate `G`, declared like any other, which can compile to its own PTX kernel. `wrt/1` names the inputs that get a gradient; the rest get none. `Kind` says what the rule *is*, because that decides how it is tested:

- `exact`: `G` is the true vector-Jacobian product of the forward predicate. It applies only where the forward is smooth in the `wrt` inputs.
- `surrogate(Model)`: `G` is a deliberate approximation, defined by `Model`. The main case is the statistical derivative proposed for the WAM (WAM_CIRCUIT_IR_PROPOSAL.md, Theory §2). It gives the expected gain of a step function under declared input noise, for example `surrogate(statistical(noise(gaussian(Sigma))))`. No autodiff produces that.

```prolog
:- ptx_predicate(gate/3, [
       inputs([x-real, t-real]),
       outputs([y-real]),
       gradient(by(gate_vjp/5, wrt([x]),
                   surrogate(statistical(noise(gaussian(0.25))))))
   ]).

% gate_vjp(X, T, Y, GY, GX): the declared backward rule for gate/3.
% Arguments, in order: the forward inputs, the forward outputs, one
% upstream gradient per output, then one gradient per wrt/1 input.
:- ptx_predicate(gate_vjp/5, [
       inputs([x-real, t-real, y-real, gy-real]),
       outputs([gx-real]),
       gradient(stop)
   ]).
```

The pairing rule is fixed: `G`'s arguments are the forward inputs, then the forward outputs, then one upstream gradient per output, then one gradient per `wrt` input. The compiler checks `G`'s arity and declared types against this rule, and rejects the pair if they don't match. In both frameworks the backward pass runs `G`'s kernel on the saved inputs and outputs:
- **PyTorch:** an `autograd.Function` whose `backward` launches `G`;
- **JAX:** a `jax.custom_vjp` whose backward launches `G`.

`G` itself uses `gradient(stop)`, since second derivatives are out of scope.

**Testing follows `Kind`:**
- **`exact`:** compare `G` with a float64 reference of the same derivative, and with directional finite differences of the forward in float64. The tolerances are stated for the float32 kernel.
- **`surrogate(statistical(...))`:** compare `G` with the derivative of the forward smoothed under the **declared noise model**. That means its analytic expectation where there is one, or a fixed-seed Monte Carlo estimate with a stated error bound. Do *not* compare it with finite differences of the hard forward step: those are zero almost everywhere and infinite at the step, and the surrogate is meant to differ from them.

**Table reads:** `index_read` is discrete in its index, so there is no gradient with respect to the index. It is still differentiable in the *value* it reads: the gradient with respect to a table entry is the upstream gradient sent back to the slot that was read. That matters once tables can be `params(learnable)` (§4.1), and can then be declared as an `exact` rule.

### 4.4 `gradient(generated)`: later, not in the first slice

Here the compiler would derive a backward kernel by reverse mode over the forward circuit. That only makes sense where every op on the path is smooth, or has a declared surrogate. It is left out of the first slice.

## 5. Per-row results and errors

The kernel writes three extra outputs per row, **on the device**, next to the declared outputs:
- `status`: ok, fail, incomplete or error;
- the index of the first failing exact-mode check;
- the offending value.

Nothing is read back to the host during a call, which is the no-sync claim. The caller reads the status tensor when it chooses to, for example after a training epoch, or masks rows by status on the device.

The host can turn a failing row into the reference evaluator's exact `ValueError` message, as #4493 does today. That is a **debug wrapper** (`checked(op)`), which reads the status back and raises on the first failing row. It synchronises by design and is not part of the no-sync claim.

## 6. Loading in PyTorch (first)

#4493's loader owns its device buffers and its stream. A PTX predicate needs a different interface: it borrows PyTorch's memory and stream. That interface is new work and the core of the first slice.

- **Context:** load the module with `cuda-python` (`cuModuleLoadData` on the PTX) in PyTorch's primary context, the one `cuDevicePrimaryCtxRetain` returns, so pointers from PyTorch are valid in the kernel.
- **Memory:** pass the tensors' `data_ptr()` values directly, so there are no copies. Inputs must be contiguous, row-major float32 on the same device; the wrapper checks this. Outputs and the status tensors are allocated by the wrapper with `torch.empty` on that device. Tables are uploaded once into tensors the op holds, so they are shared by every row rather than copied per thread.
- **Stream:** launch on `torch.cuda.current_stream(device).cuda_stream`, so the op is ordered with surrounding PyTorch work. It must be correct on a **non-default stream**, which the first slice tests explicitly.
- **Wrapping:** a `torch.library.custom_op("unifyweaver::tree_distance", mutates_args=())` with `register_fake` for shapes, so `torch.compile` treats it as one opaque node. The gradient setting (§4) decides the autograd wrapper around it.
- **Kernel interface:** #4493's kernel reads the circuit's internal state (wires and tables) for each thread. A PTX predicate instead maps the columns `in[i, :]` to `out[i, :]` and `status[i]`, with tables shared by every row. That changes the loads and stores the code generator emits around the same body.

## 7. Loading in JAX (after the PyTorch interface is stable)

JAX has no "launch this PTX on my stream" call. Once the borrowed-memory, borrowed-stream interface of §6 is stable, the routes are:

1. **XLA FFI custom call:** a small C++ shim, registered with `jax.ffi.register_ffi_target`, launches the same PTX on XLA's stream with XLA's buffers. It has the same semantics as the PyTorch path, and the same kernel shares the parity tests. It needs a compiled extension.
2. **Pallas** (Triton on GPU): generate a Pallas kernel from the same Circuit IR, not raw PTX. There's no C++, but the code is no longer our PTX, so parity has to be re-established.
3. **`jax.pure_callback` to the host:** for tests only.

The recommendation is the FFI shim, after the PyTorch slice. Gradients use `jax.lax.stop_gradient` and `jax.custom_vjp` as in §4.

## 8. First slice: exact tree distance

The first op is **exact tree distance** over a resident ancestry table, for known node IDs, as one PyTorch op. It is *not* the re-ranker's leaky Laplacian solve, which is an iterative floating-point solver and a later slice (§2, item 3).

- **Op:** `tree_distance/3` with `params(frozen)` and `gradient(stop)`. It reads resident `parent` and `depth` tables, with the walk to the lowest common ancestor unrolled to the declared `max_depth`. The result is `depth[a] + depth[b] − 2·depth[lca(a, b)]`, in exact integers.
- **Correctness:**
  - against SWI-Prolog on many rows;
  - against the current exact-distance path (the resident tables of #4469 and the vectorised decode of #4470) on the GTX 1660 SUPER;
  - against the #4493 simulator on the CPU.
  - Unknown node IDs and rows over the bound must come back as per-row `error` or `incomplete` status, never as a distance.
- **Streams and memory:** run on PyTorch tensors, both on the default stream and on a non-default `torch.cuda.Stream()`, with surrounding work on that stream, and check the results are identical. The status tensor stays on the device. Only the debug wrapper reads it back.
- **Gradient stop:** a small model `x → layer A → op → layer B → loss`. After `backward()`, layer B's parameters get non-zero gradients, so training still reaches layers after the op. Layer A gets **no** gradient through the op: its parameters' `.grad` stays `None`. The op's outputs have `requires_grad=False`, and the op holds no parameters the optimizer could see.
- **Not in this slice:** `by/3` rules, generated gradients, learnable parameters, and JAX.

The second slice adds one `gradient(by(..., exact))` pair on a smooth predicate, tested against a float64 reference and directional finite differences. It also adds one `surrogate(statistical(...))` rule, tested against its declared noise model (§4.3).

## 9. Open questions

- The real-valued (smoothed) mode: which float rules apply, and how exactness is stated once values aren't integers.
- A kernel design for iterative solvers, starting with the leaky Laplacian behind the re-ranker.
- Gradients with respect to tables or learnable parameters (§4.1, §4.3).
- Variable-length outputs (lists), and predicates with several answers per row: today these are rejected by the contract in §2.
- Whether the compiler should choose between the direct and WAM-circuit routes, and how that choice is reported.
