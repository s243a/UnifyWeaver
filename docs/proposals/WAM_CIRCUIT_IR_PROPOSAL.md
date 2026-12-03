# Proposal: WAM → Circuit IR (Handwired-inspired neural/symbolic target)

Status: Draft / discussion
Inspiration: [chenglou/handwired](https://github.com/chenglou/handwired)

## Motivation

Handwired builds exact FP32 circuits from a tiny set of primitives
(`affine`, `reglu`, `boolean`, `indexRead`) over a fixed table of source
cells, executed as a recurrent loop (`state` → `next`). A WAM step is a
fixed state transition, so it can be expressed as such a circuit. The
resulting network is an exact symbolic WAM at initialization, and can then
be trained on general logic problems and allowed to drift away from the
strict WAM architecture.

Rather than transpiling WAM → JavaScript → Handwired (JS is only Handwired's
host builder language, and dynamic objects/loops would have to be stripped
back out), UnifyWeaver should lower WAM directly into a small **Circuit IR**
with multiple backends (Handwired first, then PyTorch/JAX/ONNX).

## Theory

1. **WAM as initialization.** Compile a WAM step into exact weights. This is
   a structured prior, not a fixed final architecture; training on logic
   tasks fine-tunes it (frozen kernel first, then gradual unfreezing).
2. **Gradients through discontinuities.** Comparisons, booleans and table
   reads are step functions. Use statistical gradients / describing
   functions (expected gain of a nonlinearity under an input distribution)
   to linearize them during training; straight-through and backward-difference
   estimators are fallbacks. Exact versions are restored at inference.
3. **Inputs.** Text (JSON) is encoded with a pretrained model's hidden layer
   (e.g. Qwen 0.5B) and mapped into the circuit's input space either by an
   MLP projection or by attention over the token-embedding stream.
4. **Memory.** External memory is a JSON object; updates are a stream of JSON
   diffs, processed the same way (embedding + attention). After training,
   the text form of memory may be discarded and only embeddings kept.
   Exactness tradeoff: a split of latent memory (compressed, heuristic) and
   a small symbolic working memory (exact heap/trail) may be needed.
5. **Feedback loops.** Feeding outputs back to inputs gives a loop transform.
   Vector feedback generalizes better and is differentiable (BPTT);
   text feedback is valuable for generating inspectable training data.
6. **Hybrid training via masking.** Randomly mask portions of the text input
   (modality dropout) so the system relies on latent/vector state and is
   less dependent on text.

## Circuit IR sketch

Every wire is FP32 with a declared domain (`bool`, `grid(Lo,Hi)`) so backends
can check exactness (integers exact within ±2^24).

```prolog
state_table(heap_tag, size(H), grid(0,3)).      % 0=REF 1=CON 2=STR 3=LIS
state_table(heap_val, size(H), grid(0,MaxId)).
state_table(reg_tag,  size(R), grid(0,3)).
state_table(reg_val,  size(R), grid(0,MaxId)).
state_wire(fail, grid(0,1)).
```

Primitives:

- `affine(Out, Bias, [W*X, ...])`
- `reglu(Out, Gate, Val)` — relu(Gate)*Val
- `boolean(Out, Expr)` — exact `{0,1}` comparison/logic
- `index_read(Out, Table, Index)` — exact `Table[Index]`
- `param(Out, Init, frozen|learnable)`

Macros (expand to primitives): `select/4`, `table_write/5`
(masked write: slot i updated when `Enable * (Index == i)`), `unroll/5`.

### Example: deref step and get_constant

```prolog
step_deref(A0, A1, [
    index_read(Tag, heap_tag, A0),
    index_read(Val, heap_val, A0),
    boolean(IsRef, eq(Tag,0)),
    boolean(NotSelf, neq(Val,A0)),
    reglu(Follow, IsRef, NotSelf),
    select(A1, Follow, Val, A0)
]).

op_get_constant(C, Ai, [
    index_read(Start, reg_val, Ai),
    unroll(K, step_deref, Start, Addr),
    index_read(Tag, heap_tag, Addr),
    index_read(Val, heap_val, Addr),
    boolean(IsRef, eq(Tag,0)),
    boolean(IsCon, eq(Tag,1)),
    boolean(Match, eq(Val,C)),
    table_write(heap_tag, Addr, 1, IsRef),
    table_write(heap_val, Addr, C, IsRef),
    boolean(Ok, or(IsRef, and(IsCon,Match))),
    boolean(fail, or(fail, not(Ok)))
]).
```

Note: a JSON property lookup is not directly compilable; JSON memory is
lowered to interned integer IDs in parallel numeric tables.

## Relation to TensorFlow/XLA

Structurally the IR is a minimal static graph like TF1 `GraphDef` / XLA:
`index_read` ≈ `tf.gather`, `select` ≈ `tf.where`, `table_write` ≈
`tensor_scatter_nd_update`, `param` ≈ `tf.Variable(trainable=...)`. It
differs by enforcing exact integer grids and a 4–5 op surface. TF/JAX/PyTorch
are natural training backends.

## Prototype milestones

1. Define IR terms + an interpreter in Prolog for reference semantics.
2. Lower `deref` (bounded K), `put_variable`, `get_constant`, `unify_value`.
3. Handwired backend; verify against existing WAM tests.
4. PyTorch backend with describing-function gradients.
5. Attach Qwen 0.5B embedding encoder, JSON-diff memory stream, masking.
6. Train on general logic problems; measure drift vs. exactness.

## Open questions

- Cost of masked writes as heap grows (banking, host-applied writes).
- Choice of unroll bound K and step budget per query.
- How much symbolic working memory must stay exact after training.
