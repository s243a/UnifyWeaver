# Proposal: Prolog predicates compiled to PTX, used inside PyTorch or JAX

Status: proposal, docs only. Nothing here is implemented yet.

It builds on:
- the opt-in PTX backend in #4493 (`ptx_codegen.py`, `ptx_backend.py`). Its CUDA smoke test passed 31/31 on a GTX 1660 SUPER;
- the PyTorch Circuit IR backend (#4491);
- [WAM_CIRCUIT_IR_PROPOSAL.md](WAM_CIRCUIT_IR_PROPOSAL.md), which covers `param(Out, Init, frozen|learnable)` and statistical gradients;
- [DECLARATIVE_TRAINED_MODELS_PROPOSAL.md](DECLARATIVE_TRAINED_MODELS_PROPOSAL.md), which covers declared contracts, frozen experts, and PyTorch code generated from the declaration.

## 1. The idea

Declare in Prolog that a predicate compiles to one PTX kernel. Then call it as an op inside a PyTorch or JAX program, on device tensors, with no round trip to the host. The declaration also says how the op takes part in training. Most of the time it is **frozen**, a fixed system outside the optimization loop. When it needs a gradient, that gradient is usually **declared separately**, for example the statistical derivative proposed for the WAM, which no autodiff would produce.

What #4493 already gives us:
- a lowering from Circuit IR to a fused PTX kernel, with one GPU thread per state of a batch;
- exact mode (±2^24 integers);
- a first-error report that matches the reference evaluator's message;
- a driver-API loader, and a CPU simulator of the same instructions.

This proposal adds three things on top: a declaration, a per-row tensor interface, and gradient modes.

## 2. What can be declared

A predicate qualifies when, for each input row, it computes a fixed number of outputs without backtracking into the caller. Under the same kind of contract as the candidate contract in the trained-models proposal:

1. **One answer per row.** A row with no answer, or more than one, is not silently dropped or duplicated. It is reported per row (§5).
2. **Fixed shapes.** The inputs and outputs are a fixed list of scalars per row. Lists of unbounded length are out of scope for the first slice.
3. **Exact mode first.** Values are integers within ±2^24, carried in float32, exactly as in the Circuit IR's A4/A13 contract. A smoothed, real-valued mode comes later, together with the gradient modes that need it.

There are two lowering routes, and the declaration doesn't choose between them; the compiler does:

- **Direct (preferred).** Arithmetic, comparisons and table lookups lower straight to Circuit IR primitives (`affine`, `reglu`, `boolean`, `index_read`, `param`). This gives small kernels, roughly tens to hundreds of instructions.
- **Through the WAM circuit.** Any predicate the WAM compiles can run as repeated WAM-step circuits. This is general but heavy: a full machine step is thousands of ops, and a launch per step. It's the fallback.

## 3. The declaration

```prolog
:- ptx_predicate(hop_count/3, [
       inputs([a-int, b-int]),       % one row = (A, B)
       outputs([hops-int]),
       tables([parent/2]),           % facts loaded once as device tables
       target(sm_75),                % GTX 1660 SUPER; a parameter
       gradient(frozen)              % the default
   ]).
```

- `inputs` and `outputs` fix the column order of the tensors.
- `tables` lists the fact predicates the kernel reads. They become device tables, uploaded once.
- `target` and an optional `ptx_version` are passed through to the code generator.
- `gradient(Mode)` is one of the three modes in §4.

## 4. Gradient modes

The three modes are declared explicitly, and none of them assumes autodiff.

### 4.1 `gradient(frozen)`: the default, and likely the common case

The op is a fixed system: it has no backward pass and no parameters the optimizer can see.
- **PyTorch:** a custom op with no autograd formula. Its outputs are marked non-differentiable (`ctx.mark_non_differentiable`), and its inputs are not needed for backward, so autograd never saves them.
- **JAX:** the op is wrapped as `jax.lax.stop_gradient(op(x))`, or as a `jax.custom_vjp` whose backward returns zeros. Either way, gradients stop at the op.

A frozen op can still sit in the middle of a model; it just passes no gradient upstream.

### 4.2 `gradient(by(G))`: gradient given by a second, declared predicate

The gradient comes from a separate predicate `G`, which is declared like any other and can compile to its own PTX kernel. This covers the statistical derivative suggested for the WAM: the expected gain of a step function under declared input noise (WAM_CIRCUIT_IR_PROPOSAL.md, Theory §2). No autodiff produces that.

```prolog
:- ptx_predicate(gate/3, [
       inputs([x-real, t-real]),
       outputs([y-real]),
       gradient(by(gate_vjp/5, wrt([x])))   % only x gets a gradient
   ]).

% gate_vjp(X, T, Y, GY, GX): vector-Jacobian product for gate/3.
% Inputs: the forward inputs, the forward outputs, and the upstream
% gradient for each output. Output: one gradient per wrt/1 input.
:- ptx_predicate(gate_vjp/5, [
       inputs([x-real, t-real, y-real, gy-real]),
       outputs([gx-real]),
       gradient(frozen)
   ]).
```

The pairing rule is fixed: `G`'s arguments are the forward inputs, then the forward outputs, then one upstream gradient per output, then one gradient per input listed in `wrt/1`. The compiler checks `G`'s arity and declared types against this rule, and rejects the pair if they don't match.

In both frameworks the backward pass runs `G`'s kernel on the saved inputs and outputs:
- **PyTorch:** `torch.library.register_autograd` (or an `autograd.Function`) calls `G` in backward.
- **JAX:** `jax.custom_vjp` keeps the inputs and outputs as residuals, and its backward calls `G`.

`G` is usually frozen itself, since second derivatives are out of scope.

### 4.3 `gradient(generated)`: optional, later

The compiler derives a backward kernel by reverse mode over the forward circuit. This only makes sense where every op on the path is smooth. Comparisons, Booleans and `index_read` are step functions, so a predicate that uses them must name a surrogate for each one, for example a describing function or a straight-through estimator, or the compiler refuses. This mode is the least important of the three, and it's not part of the first slice.

### 4.4 Learnable parameters

`param(_, _, learnable)` values inside a predicate are a separate axis from the gradient mode. The first slice doesn't support them: every `param` in a PTX predicate is frozen. Training them needs gradients with respect to the parameters, which is a `by/1`-style declared VJP with parameter outputs.

## 5. Per-row results and errors

The kernel gets three extra outputs per row, next to the declared outputs:
- `status`: ok, fail or incomplete;
- the index of the first failing exact-mode check;
- the offending value.

The host turns a failing row into the reference evaluator's exact `ValueError` message, as #4493 does today. A `check_errors` option on the op controls when that happens:
- `eager` (default): one device-to-host read per call; raises on the first failing row.
- `deferred`: returns the status tensor and leaves the checking to the caller. This suits training loops that must not synchronise.
- `off`: no checks, for benchmarks only.

## 6. Loading in PyTorch (first)

- **Load:** the same CUDA driver path as #4493 (`cuda-python`: `cuModuleLoadData` on the PTX). CuPy's `RawModule` would also work, but it's a much heavier dependency. Load in PyTorch's primary context, which is the one `cuDevicePrimaryCtxRetain` returns, so the pointers are shared.
- **Launch on PyTorch's memory and stream.** Pass the tensors' `data_ptr()` values and `torch.cuda.current_stream().cuda_stream` to `cuLaunchKernel`. There are no copies and no extra synchronisation, and the inputs must be contiguous, row-major float32.
- **Wrap as a custom op.** `torch.library.custom_op("unifyweaver::hop_count", mutates_args=())`, with `register_fake` for shapes, so `torch.compile` treats it as one opaque node. The gradient mode decides the autograd registration (§4).
- **Kernel interface change:** #4493's kernel takes the circuit's internal state (wires and tables) for each thread. A PTX predicate instead needs `in[i, :]` → `out[i, :]` columns, with tables shared by every row rather than copied per thread. That is a small change to the loads and stores the code generator emits around the same body.

## 7. Loading in JAX (second)

JAX has no "launch this PTX on my stream" call, so there are three routes:

1. **XLA FFI custom call:** a small C++ shim, registered with `jax.ffi.register_ffi_target`, loads the PTX module once and launches it on XLA's stream. It has the same semantics as the PyTorch path and needs a compiled extension.
2. **Pallas** (Triton on GPU): generate a Pallas kernel from the same Circuit IR, not raw PTX. There's no C++ and it's integrated with `jit`, but the generated code is no longer our PTX, so parity has to be re-established.
3. **`jax.pure_callback` to the host:** for tests only, since it defeats the point of the GPU.

The recommendation is the FFI shim, so that PyTorch and JAX run the *same* kernel and share the parity tests, with Pallas as the fallback if the build step is unwelcome. Gradients use `jax.custom_vjp` as in §4.

## 8. First slice

1. **One frozen predicate on the direct route:** a hop count or tree-distance lookup over a `parent/2` table, declared `gradient(frozen)`. Call it from PyTorch as a custom op. Check it against SWI-Prolog on many rows on the GPU, and against the #4493 simulator on the CPU.
2. **One `by/1` pair:** a small smooth predicate and its hand-declared VJP. `torch.autograd.gradcheck` with relaxed tolerances, since the kernels are float32, checks the pair against finite differences, and the test confirms backward calls the declared `G` kernel and nothing else.
3. **Frozen checks:** outputs have `requires_grad=False`, backward through the op gives no gradient upstream, and the optimizer sees no parameters.
4. **Error rows:** a row that breaks exact mode raises the reference's message under `eager`, and shows in the status tensor under `deferred`.
5. **JAX:** the FFI shim and the same tests, after the PyTorch slice.

## 9. Open questions

- The real-valued (smoothed) mode: which float rules apply, and how exactness is stated, once values aren't integers.
- Gradients with respect to tables or learnable parameters (§4.4).
- Variable-length outputs (lists), and predicates with several answers per row: today these are rejected by the contract in §2.
- Whether the compiler, rather than the user, should choose between the direct and WAM-circuit routes for a given predicate, and how that choice is reported.
