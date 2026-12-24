<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Proposal: exp and log in the Circuit IR, and the table gate

**Status:** all four steps of the plan are built: the table gate
(`src/unifyweaver/targets/wam_circuit_count_gate.pl`), the real-mode ops on
NumPy and JAX (`src/unifyweaver/targets/wam_circuit_real.pl`, section 2.6), their
PTX lowering (`src/unifyweaver/targets/wam_circuit_py/ptx_real.py`, section 2.8) and
the relaxed rules on those ops, opt-in
(`src/unifyweaver/targets/wam_circuit_relaxed.pl`, section 2.7).
Revision 2 folds in dot's review of 37f1c58.
**[John]** marks John's ideas, **[dot]** dot's, **(measured)** what was run
for this note, **(inferred)** what comes from documentation or reasoning and
still needs measuring. **Open:** questions for review.

Builds on: A7 relaxed mode (`relaxed_logic.py`, #4520/#4521), the circuit
gates (#4536), the three-valued gating note (PyroLogi #13), soft verdicts
(PyroLogi #14) and the look-ahead on probability ranges (PyroLogi #17,
`proposals/gating/gpu_lookahead_probability_ranges.md`).

## Summary

1. **Add exp and log to the Circuit IR**, as a *real-valued* op family
   that only real (relaxed or soft) circuits may use. Exact mode stays as
   it is: integers within ±2^24, bit-for-bit parity with Prolog.
2. **Make the threshold table the default for the hard three-valued
   gate.** For counts `hits(K, N)` the verdict "likely / unlikely /
   unknown" is a pair of integer thresholds per `N`. The circuit reads them
   with two table reads and decides with two integer comparisons, exactly,
   with no new primitive. It is an exact decision about soft evidence;
   hard evidence still overrides it.
3. **Keep exp/log for what the table can't do:** relaxed training
   (gradients), evidence summed in bits, softmax/Boltzmann scoring, and
   fractional counts.
4. **The logistic function is where the two meet.** σ is built from one
   saturated exponential on each side of zero, its inverse is the log-odds,
   and the relaxed form of the table gate is a single sigmoid on the integer
   margin.

**[John]** framing: the hard gate can work without Boltzmann statistics,
but the IR should still be able to express them.

## 1. Today

- **Exact IR ops** (`evaluator.py`): `affine`, `reglu`, `boolean`,
  `index_read`, `param`, `slot_assign`, plus macros such as `select` that
  `cir_expand_op/2` expands. Every wire is an integer within ±2^24.
- **Row lowering** (`ptx_row_lower.pl`, S2): `+`, `-`, `*`, `min`, `max`,
  `abs`, `sign` and comparisons. Any other function is refused as
  `no_primitive(F/A)` and any non-integer constant as `not_exact(N)`.
- **Relaxed mode** (`relaxed_logic.py`): already uses `logsumexp` for ∃/∀
  at temperature τ, `sigmoid` for counting thresholds and the veto, and
  `softmax` for context mixing. It is hand-written JAX beside the IR, not
  IR ops.
- **Soft verdicts** (PyroLogi `soft_verdict.pl`): the Beta tail is computed
  in float64 with `log`, `exp`, `lgamma` and a log-sum-exp. PyroLogi #17
  noted the IR has no log/exp and sketched a lookup table (section 3 there).

## 2. exp and log as IR ops

### 2.1 Op set

| Kind | Ops | Notes |
|---|---|---|
| primitive | `exp`, `log`, `exp2`, `log2`, `log1p`, `expm1` | unary, real wires |
| composite | `sigmoid`, `softplus`, `logit`, `logaddexp` | each with a stated stable form (section 4) |
| reduction | `logsumexp(Xs, Mask)` | max-shifted, masked like `soft_max` |

- Composites are ops with a reference definition, not free-form macros: the
  stable form matters for accuracy, and JAX and CUDA have native versions a
  backend can use if it meets the tolerance.
- `exp2`/`log2` are in the set because bits are the natural unit of the
  gating note and the GPU's special-function unit computes 2^x and log₂x
  directly (2.3).

### 2.2 Prolog is the source of truth

- Lowered from `is/2`: `X is exp(E)`, `X is log(E)`.
- **(measured)** SWI-Prolog 9.0.4 has `exp/1` and `log/1` but not `log2/1`,
  `log/2`, `log1p/1` or `expm1/1` (each is a `type_error(evaluable, …)`).
  So the spec defines those four in a small library (for example
  `log2(X) = log(X) / log(2)`), and the lowering recognises the library
  calls. A careful `log1p`/`expm1` reference for small x is part of that
  library.
- Reference arithmetic is float64 (SWI). Device arithmetic is float32. The
  reference result is rounded to float32 before comparing.

### 2.3 Hardware and cost (inferred, from NVIDIA documentation)

- Every CUDA GPU has `ex2.approx.f32` and `lg2.approx.f32` in its
  special-function unit (SFU). They are widely supported, not exotic.
- **Accuracy levels:**
  - `expf`/`logf` (full accuracy): NVIDIA's accuracy tables for the CUDA
    math library list maximum errors of 2 ulp for `expf` and 1 ulp for
    `logf`.
  - `__expf`/`__logf` (fast intrinsics, `-use_fast_math`): `__expf`'s error
    grows with |x|, and `__logf` has an absolute-error bound near 1, not a
    uniform few ulp **[dot]**.
  - These are results for the CUDA library, not guarantees for raw PTX
    `ex2`/`lg2` or for XLA **[dot]**. A full-accuracy PTX lowering may need
    libdevice, or a lowering of its own that is validated separately.
- **Throughput:** the SFU runs at a fraction of the FP32 rate (for example
  16 vs 64 results per clock per SM on several architectures). That is an
  architecture-specific upper bound, not a kernel's latency **[dot]**.
  Whether a few exp/log per row matter in a real kernel is for profiling to
  say.
- **float64** runs at 1/32 of the FP32 rate on Turing (NVIDIA's Turing
  tuning guide), so on John's GTX 1660 SUPER device float64 is not worth it.
  float64 stays in the reference.
- **JAX/XLA** uses its own approximations for `exp` and `log`, so results
  can differ from NumPy and CUDA in the last ulp or two.

**Proposed:** an attribute `accuracy(full | fast)`, default `full`, so a
circuit asks for the SFU shortcut explicitly. Before either level is
relied on, measure on the device: the instructions generated, flush-to-zero
(FTZ) behaviour, latency, and error **[dot]**.

### 2.4 Parity is to a tolerance

Exact mode's bit-for-bit parity can't hold for real values: backends
differ in the last bits. Two levels of tolerance **[dot]**:

- **Per op:** an ulp or absolute-error target for each op and accuracy
  level, measured against the float64 reference evaluated on the *same
  float32 operands* and rounded to float32.
- **Per output:** composed circuits declare an absolute plus relative
  tolerance for each output, fixed *before* testing. Per-op ulps are not
  simply added along the expression: a later op can amplify an earlier
  error (a `log` near 1, for example).
- Reports keep measured errors apart from the declared bounds.
- **Ambiguity bands** apply only to decisions taken from real values. A
  decision must match wherever the reference lies outside the error band
  around its threshold, and is reported as ambiguous inside it, as the
  relaxed tests already do. Table bits (section 3) and error statuses
  (2.5) are never excused this way: they must match exactly.
- Before relaxed mode moves onto these ops, check derivatives as well as
  values.

### 2.5 Domain rules: no NaN on any wire

**(measured)** in SWI 9.0.4 with default flags:

| Expression | Result |
|---|---|
| `log(0)`, `log(0.0)` | `evaluation_error(float_overflow)` |
| `log(-1)` | `evaluation_error(undefined)` |
| `exp(1000)` | `evaluation_error(float_overflow)` |
| `exp(-1000)` | `0.0` (underflow ignored) |

With `float_zero_div=infinity`, `float_undefined=nan`,
`float_overflow=infinity` the same calls give `-inf`, `NaN` and `+inf`. In
standard order SWI puts NaN first (`msort` gives `[NaN, -inf, 0, 1.0]`),
while `NaN < 1` and `NaN =:= NaN` both fail.

NaN is where the backends disagree most: PTX `min`/`max` return the non-NaN
operand, while `jnp.maximum` propagates NaN (inferred, from their
documentation). This is the same family of question dot raised about mixed
and NaN comparisons in the cell comparator (#4522). Proposed rules, a
**float32 contract inspired by SWI's defaults, not SWI's flags taken
literally [dot]**:

1. **Domains, for every op.** Inputs must be finite by default. Also
   `log`, `log2`: x > 0; `log1p`: x > −1; `logit`: 0 < p < 1. `exp`,
   `exp2`, `expm1`: an error when the float32 result would overflow.
   Underflow gives 0, as in SWI.
2. **A violation is `eval_error`, its own terminal status [dot]**, carrying
   the op (or check) number and the cause. It is not `bad`, which means
   invalid input. There is no automatic fallback on an arithmetic error.
3. **Only active lanes latch it.** Operands are guarded before a
   speculative or masked op runs, so an untaken branch or a padding lane
   can't raise it, as `reglu(R, X)` masks exact-mode inputs today. The value
   wire then carries 0, and validity travels on its own wire, never inferred
   from the 0.
4. **The float32 boundaries are part of the spec.** float32 `exp`
   overflows above x ≈ 88.72 and reaches 0 below x ≈ −103.97 (subnormals
   from −87.34) **(measured, NumPy)**, far inside float64's range. The spec
   fixes the overflow boundary as a float32 input value and states the
   subnormal and FTZ behaviour. **Status parity is exact, even at the
   boundary [dot]**: tests pin the neighbouring float32 inputs on both sides
   of each overflow and domain boundary, and masked invalid arguments.
5. **Extended values only on request.** `-inf` is the identity of a masked
   `logsumexp`, so a circuit may declare `extended(neg_inf)` for that op
   alone, as `relaxed_logic.soft_max` already does while guarding against
   `inf − inf`. The `-inf` must not flow into other arithmetic. Without the
   option, an empty or all-masked `logsumexp` gives an empty/invalid
   status, not a value. NaN is never allowed, under any option.
6. **Real wires never feed the hard gate's presence bit.** This is A7's
   rule and dot's caution from #4521: soft values may weight defaults but
   never soften hard evidence.

### 2.6 As built (step 2: NumPy and JAX, CPU only)

`wam_circuit_real.pl` holds the definitions, a float64 reference evaluator,
the lowering from arithmetic expressions and the JSON export.
`wam_circuit_py/real_circuit.py` runs the export on NumPy and JAX. Choices
that 2.1 to 2.5 left open:

- **A real circuit is its own term**, `real_circuit(Inputs, Ops, Outputs)`,
  with real and bit wires. The exact evaluators are unchanged and refuse its
  ops, and no op leads from a real wire to an exact circuit, which is how
  rule 6 of 2.5 is kept. Besides the ops of 2.1 it has `+ - * /`, `min`,
  `max`, `abs`, negation, compares, a select and and/or/not on bits, because
  guards and the scaling by τ need them.
- **The arithmetic is named `float32_ftz`** in the exported circuit and in
  every result. It is not IEEE float32 with its subnormals **[dot]**:
  subnormal operands and results are 0 on every backend and in the
  reference. JAX on CPU already treats them as zero, `x > 0` included
  **(measured, 0.12.2)**, while NumPy keeps them, so without a rule `log` of
  a subnormal would be an error on one and a value on the other. This
  replaces the subnormal range in rule 4 of 2.5: `exp` gives 0 below about
  −87.34. A result flushes if it is below 2^−126 after rounding to 24 bits
  with no lower limit on the exponent. So 2^−126 · (1 − 2^−24) is 0, though
  gradual underflow (NumPy) would round it up to 2^−126 and x86 flushing
  (JAX) gives 0. Products and quotients near 2^−126 are therefore decided on
  a copy scaled by 2^64, the same way on every backend. Host inputs must be
  float32 values, subnormals included, so no cast can round one up past the
  flush.
- **Every lane has a validity bit.** An inactive lane has value 0 and no
  validity, and an active op that reads it is an error (`invalid_operand`),
  not a computation on 0.
- **`eval_error(Op, Cause)`** names the first failing op. Causes:
  `invalid_operand`, `non_finite`, `domain`, `overflow`, `empty`. The host
  gets no output values with it.
- **Status is exact per op**, as a function of the float32 operands. In a
  composed circuit an operand that was itself computed can differ in its last
  bits between backends, so one that lands on a boundary can still give
  different statuses. Such a circuit has to guard the operand; nothing in the
  tests excuses a status difference, and the evaluator doesn't reject
  operands for being near a boundary, which would change the function's
  domain **[dot]**.
- **Gradients** are those of the unflushed function (straight through the
  flush) and are pinned next to the ends of each domain. After an
  `eval_error` they mean nothing.
- **`logit`** is computed as `log1p((2p − 1)/(1 − p))` for p ≥ ½ and mirrored
  below, not as `log(p/(1 − p))`, which loses accuracy near ½.

Limits, in float32 ulps, were committed before any backend ran. Errors are the
largest seen on about 1,200 to 1,800 dumped operands per op, plus 200,000 to
600,000 more for each function from `exp` to `softplus` and `logit` below;
`logsumexp` had 60 runs of up to 1,000 members. **(measured, NumPy 2.5.3 and JAX 0.12.2 on one x86-64 cloud CPU)**

| Ops | Limit | NumPy | JAX |
|---|---|---|---|
| `+ - * /`, `min`, `max`, `abs`, negation, `floor` | 0 (exact) | 0 | 0 |
| `exp`, `expm1`, `log1p` | 4 | 2 | 2 |
| `log`, `exp2` | 4 | 3 | 1 |
| `log2` | 4 | 2 | 1 |
| `sigmoid` | 12 | 3 | 2 |
| `softplus` | 16 | 3 | 2 |
| `logit` | 8 | 2 | 2 |
| `logaddexp` (ulps of the largest operand) | 16 | 1 | 1 |
| `logsumexp` of N (same) | 16 + N | 1 | 1 |
| `sum` of N (ulps of the members' summed size; added in step 4) | N | 1 | 2 |

NumPy picks its loops by CPU, so its errors can differ on another machine;
the limits come from its documented bound of 4 ulp, not from this table.

Not covered here: derivatives beyond those pinned points (2.7 has the full check
for the relaxed rules), and the GPU (2.8).

### 2.7 The relaxed rules on these ops (step 4: NumPy and JAX, CPU only)

`wam_circuit_relaxed.pl` states the relaxed rules once, as Prolog arithmetic:
the soft connectives, ∀/∃, the counting sides, the veto, the staged gate, the
keep mask and the context mix. Each is one real circuit, exported to
`wam_circuit_py/relaxed_rules.json`; CI compares the file with a fresh export.
`wam_circuit_py/relaxed_circuits.py` runs them behind the same functions as
`relaxed_logic.py`. `relaxed_quant/4` also gives one circuit for a whole
quantified formula, which is what a PTX lowering would take.

**Opt-in for now [dot].** `relaxed_logic.py` is unchanged and stays the
default: it is faster and takes float64. A caller opts in by importing from
`relaxed_circuits`. Making that the default is a decision of its own, after the
cost below.

- **New in the op set:** `sum(X, Mask)`, 0 with no members, and `floor` (for
  "more than half"). A vector's size can be a name such as `n` that the inputs
  fix, so one circuit serves every domain size.
- **The sum's overflow rule.** A reduction has at most 2^24 members, and each
  member of a sum over N lanes is at most L = 2^(126 − ⌊log₂ N⌋) in size, else
  the op is an `overflow`. With all members at L and of one sign, every partial
  sum is k · L with k ≤ 2^24, which float32 holds exactly, and N · L < 2^127.
  Rounding keeps order, so smaller or mixed members give no larger partial sum.
  Hence no order of adding overflows and the op's status is the same
  everywhere. It is stricter than needed when members cancel **[dot]**. The
  value still depends on the order in its last bits, so a circuit has to guard
  a later domain check on a sum that cancels, as 2.6 says of any computed
  operand **[dot]**.
- **Softmax** is exp(z − logsumexp(z)) divided by its own sum. The rounding of
  the logsumexp is a common factor, so the division removes it. It can't
  restore what dividing the logits by τ has lost: [0, 2] and
  [16777216, 16777218] differ by a common shift, but at τ = 3 the second pair's
  gap in float32 is ½ instead of ⅔, so its second weight is 0.622, not
  0.661 **[dot]**. The accuracy below is claimed for logits in [−8, 8] only;
  larger ones should be centered before the call.
- **Presence** stays a bit wire: an input, or a compare on exact hard scores
  inside the same circuit. Where it is set the defaults are not read, so their
  gradient is exactly 0; no real value reaches an exact circuit.
- **Status.** `run_rule` and `run_circuit` return the failing op and cause of
  each batch element, also under `jit`, and refuse bits that aren't Boolean.
  The drop-in functions have no room for a status, so there a failed batch
  element is NaN, never a 0 that reads as "false", and the other elements and
  their gradients are unchanged.
- **Constraints of the new functions, not of `relaxed_logic`:** results are
  float32 even for float64 inputs, −inf logits in the context mix are an error,
  and the gate's wires are 0 in the padding.

**Accuracy.** `relaxed_logic.py` in float64 is the oracle. A limit for every
output, and one for every output-input derivative as a polynomial in 1/τ, were
committed before any backend ran. They are worst-case rounding bounds and stay
as they were; what was observed stands beside them **[dot]**. 256 random calls
per size, τ from 2^−10 to 1 (from 1/16 for the mix), τ_c from ¼ to 4
**(measured, JAX 0.12.2, one x86-64 cloud CPU)**:

| Rule | Value limit | Largest value error | Largest share of a gradient limit |
|---|---|---|---|
| soft ∧, ∨ | 3e-6 | 1.0e-7 | 3% |
| soft max, min (up to 128 members) | 2.5e-5 | 3.7e-7 | 8% |
| tallies L and U (16 members) | 2e-5 | 1.0e-6 | 0% |
| at least, at most, exactly, most | 6e-6 | 1.6e-7 | 0.7% |
| veto | 3e-6 | 8.0e-8 | 0.8% |
| gate | 1e-6 to 5e-6 | 1.0e-7 | 5% |
| keep mask, sums over 16 candidates included | 1e-6 to 1e-4 | 1.2e-6 | 6% |
| context mix | 3e-5 to 5e-5 | 8.5e-7 | 3% |
| 24 whole formulas with a connective | 2.8e-5 to 2.3e-4 | 5.4e-7 | 0.3% |

NumPy and JAX also match the Prolog reference's status, op and cause on every
dumped case, 48 whole formulas included. The older suite, which takes the rules
to the exact circuits' answers as τ → 0, passes on both modules.

**Cost (measured, 4-core cloud CPU, JAX, value and gradient of one step).**

| | `relaxed_logic` | `relaxed_circuits` |
|---|---|---|
| gate, 100,000 candidates: per step | 2.0 ms | 5.4 ms |
| gate: first call, compiling | 0.14 s | 0.9 s |
| `exactly(5)`, 200 × 500 members: per step | 1.0 ms | 2.8 ms |
| `exactly(5)`: first call, compiling | 0.2 s | 1.8 s |

The first version took 18 ms and 4.5 ms. The evaluator now leaves out checks
whose answer the circuit already fixes, such as the validity of an op that is
always active. On 120,000 random circuits, half of them on vectors without
lanes, it gives the same status, op, cause
and values as with every check in place.

**Callers of `relaxed_logic`.** Three demos use it, for `soft_gate` and
`context_mix`: word senses, grammar fill and sense embeddings. Their test
suites also pass with the circuits swapped in. The word-sense demo trains in
float64, so there the swap changes its loss from the seventh digit on; its
accuracy figures don't move. No caller in the repository uses −inf logits or
counts past 2^24.

### 2.8 The PTX lowering (step 3: values and status, no gradients)

`wam_circuit_py/ptx_real.py` turns a real circuit into one PTX kernel for a
batch of input sets. JAX stays the default, and training stays on JAX: the
kernel computes values and status only.

**`accuracy(full | fast)`.** An op is full unless it stands in `fast(Op)`; in an
expression, `fast(E)` marks every op of E that has a fast form. Fast changes the
limit on the error (`real_fast/2`), never the definition, the domain or the
overflow boundary. NumPy, JAX and the reference run a fast op at full accuracy.
`exp`, `exp2`, `log`, `log2`, `sigmoid`, `softplus`, `logaddexp` and `logsumexp`
have a fast form. `log1p`, `expm1` and `logit` have none, since the hardware's
exp2 and log2 lose exactly what those are for.

- **Full** needs no libdevice (2.3): each function is a polynomial in `add`,
  `mul`, `fma` and `div` with an explicit `.rn`, whose results IEEE 754 fixes and
  which PTX may not contract. A CPU therefore gives the bits a GPU must give, and
  the error can be measured there, over *all* float32 operands.
- **Fast** is `ex2.approx.ftz`, `lg2.approx.ftz` and `rcp.approx.ftz` with a
  scaling. Its limits were fixed before any GPU run, from the bounds NVIDIA
  states for the CUDA library's versions of the same thing. Where the result
  becomes 0 or would be infinite is decided on the operand, as in the full form:
  the rounding of x · log₂e alone would give 2^−126 for an x whose exp is below
  it **[dot]**.

**Full accuracy, every float32 operand of each domain (measured, CPU,
`benchmarks/wam_circuit_real_ptx/exhaustive.py`; reference glibc in float64):**

| Function | Operands | Largest error (ulp) | Limit |
|---|---:|---:|---:|
| `exp`, `expm1` | 3,241,243,161 each | 1 | 4 |
| `exp2` | 3,246,391,297 | 1 | 4 |
| `log` | 2,130,706,432 | 1 | 4 |
| `log2` | 2,130,706,432 | 2 | 4 |
| `log1p` | 3,187,671,041 | 1 | 4 |
| `sigmoid`, `softplus` | 4,261,412,865 each | 2 | 12, 16 |
| `logit` | 1,056,964,608 | 1 | 8 |

**The flush.** `float32_ftz` decides after rounding to 24 bits with no limit on
the exponent (2.6). For `add` and `sub`, `.ftz` is exactly that, since a sum that
small is exact. For `mul` and `div` the PTX manual doesn't say on which side of the
rounding `.ftz` decides, so they run without it and the kernel computes the
flush: for `a / b` from |a| · 2^126 < |b|, for `a · b` from a copy scaled by 2^64.
A flush keeps the sign of a zero, but an output is never −0, so "the same bits"
holds for zeros too **[dot]**.

**Host inputs** must be float32 values, for a batch as for a single input set. One
that isn't is refused, never rounded, since a cast could move it across a domain's
end; that is an error of the call and not an `eval_error` **[dot]**.

**Status.** A failing check records 8 · op + cause, and the smallest wins: the
first failing op, and in it the first cause of the spec's table, in any order of
lanes, loops and threads.

**Two layouts.** With a reduction, one thread runs a whole batch element and
loops over its lanes; ops of one size share a loop, and a loop that needs a lane
of an earlier one computes it again, so a kernel has no scratch memory. Without a
reduction, each lane is a thread, and the threads of one element agree on its
status by `atom.min`. A single batch element with a reduction over many lanes is
then one thread, which a GPU is bad at.

**Checked without a GPU,** on a CPU simulator that runs the same instruction list:
every case of the two parity dumps in both layouts has the reference's status, op
and cause and is within the declared limits; and on 120,000 runs of random
circuits, 48,454 of them failing, status, op, cause and validity equal the NumPy
evaluator's in every run. Every kernel assembles with `ptxas` for `sm_75`.

**On a GPU (measured, GTX 1660 SUPER, driver 591.74, commit 0287f52,
[`results/`](../../benchmarks/wam_circuit_real_ptx/results/gtx1660super_0287f52/gpu_check.md)).**
An earlier run at 486c751, before the changes marked **[dot]** above, is kept
beside it.

- **Full accuracy is bit for bit.** On every 17th operand of each domain, 1.6
  billion in all, no result differs from the CPU's, nor does any in the circuits
  of the two dumps and 1,500 runs of random ones. Status, op and cause match the
  Prolog reference everywhere.
- **Fast keeps its limits.** `exp` comes closest, with 63 ulp at x = 84.6, 93% of
  its limit; nearly all of that is the rounding of x · log₂e, not `ex2`. `log`
  reaches 75% of its limit and the others at most 50%.
- **`.ftz` on `mul`** gave 0 for 2^−126 · (1 − 2^−24), which is what the contract
  asks and what gradual underflow would not give. That is one point and not a
  proof, so the flush stays computed.

| Function | Full (ps per call) | Fast | Machine instructions, full | Fast |
|---|---:|---:|---:|---:|
| `exp` | 1.6 | 2.4 | 18 | 9 |
| `exp2` | 1.2 | 3.0 | 16 | 8 |
| `log` | 2.6 | 0.6 | 22 | 6 |
| `log2` | 2.4 | 0.7 | 22 | 5 |
| `sigmoid` | 5.7 | 2.2 | 141 | 11 |
| `softplus` | 8.3 | 4.9 | 39 | 30 |
| `expm1`, `log1p`, `logit` | 2.7, 3.9, 9.1 | | 21, 26, 157 | |

The multiply, add and checks around each call take another 6 ps and are taken off.
`sigmoid` and `logit` owe their size to the correctly rounded division, a
subroutine on this GPU. Fast `exp` and `exp2` have fewer instructions than the full
forms and still take longer.

Whole circuits, one evaluation, in ms of device time, status included. In each, up
to 64 batch elements were checked against the NumPy evaluator.

| Circuit | Full | Fast |
|---|---:|---:|
| gate, 100,000 candidates | 0.032 | 0.032 |
| context mix, 10,000 × 32 | 0.073 | 0.070 |
| K3 `exactly(2) p`, 200 × 500 | 0.105 | 0.103 |
| K3 `exactly(2) p`, 20,000 × 500 | 0.319 | 0.317 |
| K3 `exactly(2) p`, 1 × 100,000 | 10.087 | 7.737 |

JAX 0.6.2 on the same card, compiled, values only, in ms from the call to
`block_until_ready`. That includes JAX's dispatch, so it is not the same quantity as
above, and only large differences between the tables mean anything:

| Circuit | `real_circuit.py` | `relaxed_logic.py` |
|---|---:|---:|
| gate, 100,000 candidates | 0.233 | 0.207 |
| context mix, 10,000 × 32 | 1.404 | 0.208 |
| K3 `exactly(2) p`, 200 × 500 | 0.118 | 0.112 |
| K3 `exactly(2) p`, 20,000 × 500 | 1.526 | 1.285 |
| K3 `exactly(2) p`, 1 × 100,000 | 0.402 | 0.251 |

- **Full is the right default.** In the four batches fast saves 4% at most, because
  loading, checks and loops take the time. It saves 23% in the last row, which this
  layout doesn't suit anyway. Fast is worth asking for only where a kernel is mostly
  `log` or `sigmoid`.
- **The kernels are for batches.** One batch element with a reduction over 100,000
  lanes is a single thread, and JAX is about 25 times faster there, dispatch included. A reduction split
  over threads would be a third layout; it isn't built.

## 3. The table gate (proposed default for hard gating)

### 3.1 The rule

**[John]** (Dec 20) "likely belongs" means more than 95% posterior chance
that P(belongs) ≥ 0.75. "Likely doesn't belong" means more than 95% chance
that P < 0.25. Anything else is unknown. The posterior is a Beta fitted to
held-out counts (`soft_verdict/3`, Beta(1,1) by default). **[John]** prefers
statements about sets, like "the right folder is likely in the top 10"; the
held-out calibration tested "likely in the top 50".

This is an exact decision about *soft evidence*, not a proof of membership
**[dot]**. The table leaves the gate's precedence as it is: hard evidence
(such as a recorded filing) wins even when soft evidence disagrees; a hard
conflict is kept and flagged, and a soft conflict only when there is no
hard evidence. A hard-vs-soft disagreement is not flagged on its own. A
recorded filing is hard evidence of where the bookmark was put, not proof
that the folder is the only acceptable one.

### 3.2 Why a table of thresholds works

- For positive integer priors, `Pr(p ≥ x)` under Beta(A0 + K, B0 + N − K)
  equals `Pr(Binomial(N + A0 + B0 − 1, x) ≤ K + A0 − 1)`. For fixed `N` and
  prior the cutoff `K + A0 − 1` rises with `K`, so the "likely" tail rises
  and the "unlikely" tail falls **[dot]**.
- So for each `N` there is a smallest `Kmin(N)` with "likely" and a
  largest `Kmax(N)` with "unlikely". The verdict is
  `K ≥ Kmin(N)` → likely, `K ≤ Kmax(N)` → unlikely, otherwise unknown.
  When no `K` qualifies, the sentinel is `Kmin = N + 1` or `Kmax = −1`.
- PyroLogi's checks stay: 0 < Low ≤ High < 1, ½ ≤ Mass < 1, positive
  integer priors. Under them the two strict tests can't both hold. The
  precompute keeps the strict `> Mass`, and a test pins an exact tie
  (N = 0, uniform prior, Low = High = ¼, Mass = ¾ gives unknown) **[dot]**.
- With rational thresholds (3/4, 1/4, 19/20) and integer priors, the table
  can be computed with **exact integer arithmetic**: for Beta(1,1),
  "likely" is `20 · Σ_{j≤K} C(n,j) 3^j > 19 · 4^n` with `n = N + 1`. These
  exact rational semantics are the oracle. Bit parity with the float64
  `soft_verdict/3` is not promised at ties, where its rounding could fall
  either way **[dot]**.
- PyroLogi #17 tabled bounds or verdict bits per `(K, N)` pair, which is
  O(N²) slots. Monotonicity cuts that to **two integers per N**.

**(measured)** Uniform prior, defaults:

| N | Kmin (likely) | Kmax (unlikely) |
|---|---|---|
| 0 to 9 | none | none |
| 10 | 10 | 0 |
| 20 | 19 | 1 |
| 100 | 83 | 17 |
| 1,000 | 773 | 227 |
| 2,000 | 1,532 | 468 |

So nothing is "likely" until 10 of 10 held-out cases hit. I built the table
for N ≤ 2,000 by exact integer arithmetic (10 s in Python) and compared it
with PyroLogi's `soft_verdict/2` in SWI: **no disagreement** on all 80,601
pairs with N ≤ 400, nor on the 6,400 pairs at and beside the thresholds for
401 ≤ N ≤ 2,000.

### 3.3 Lowering

```
valid   = checks before any read: K, N integers, 0 =< K =< N, N =< cap
Kmin_N  = index_read(kmin_table, safe_N)     % two scalar reads
Kmax_N  = index_read(kmax_table, safe_N)
for     = valid AND boolean(ge(K, Kmin_N))
against = valid AND boolean(le(K, Kmax_N))
```

- These are today's primitives. The two bits go straight into the
  two-channel gates of #4536.
- **Malformed counts are `bad`; valid counts above the cap are
  `incomplete` [dot]**, which the host may then decide. Both verdict bits
  are masked by validity, and the read uses a safe index, so an invalid
  count can't alias a valid row (PyroLogi #17).
- As built: the IR has no `bad` status, so `bad` is an output wire. A
  circuit status of `ok` means evaluation completed, not that every count
  was valid, so the host reads both **[dot]**. Above-cap counts also latch
  the IR's own `incomplete`. In a table of candidates, a candidate with
  either flag gets no soft verdict, so the staged gate keeps it unless hard
  evidence decides.
- The loader rebuilds each table from its policy and cap and refuses one
  that differs, so a stale or edited table can't pass under a correct name
  **[dot]**.
- `cap + 1 ≤ 2^24`, and within the backend's table size and address
  limits.
- Set claims ("in the top 10", "in the top 50") use the same table. Only
  the counts change, since `K` counts held-out hits at that k.

### 3.4 Recommendation: the table is the default for hard gating

Reasons:

- **Exact.** It matches an integer reference bit for bit, so the hard gate
  keeps exact-mode parity. That is what the gate is for: the presence bit
  and the hard verdicts must not depend on rounding.
- **No new primitive.** It runs on every backend now, the PTX lowering
  included.
- **Cheap.** Two reads and two compares per claim, against an O(N)
  log-space sum per claim on the exp/log route.
- **Stable.** The table depends only on the claim policy: `Low`, `High`,
  `Mass` and the prior. New counts, new data or a different k reuse it.
  (PyroLogi #17 kept device-side quantiles for counts that change on the
  device in a training loop; with a threshold table changing counts need
  no recompute.)

Limits:

- **Recompute** whenever the policy changes. Tables are keyed by the full
  canonical policy, a source's prior override included, never shared by
  accident **[dot]**.
- **Size.** 2 × (cap + 1) integers. Start with cap 2,000, the tested range
  **[dot]**. A larger cap (8 MB in int32 at 10^6) waits until the exact
  precompute time has been measured there. **(measured, SWI 9.0.4, cloud
  CPU)** The generator as built sweeps N once instead of summing afresh for
  each N: 0.02 s at cap 2,000, 0.14 s at 10,000 and 0.86 s at 30,000. The
  cap stays at 2,000, because precompute time is not backend parity, and it
  bounds N only: a strong prior or large denominators still make the
  integers, and the precompute, larger **[dot]**.
- **Integer counts only.** Weighted or fractional counts, such as soft
  membership from relaxed mode, fall outside it.
- **Non-integer priors** (Jeffreys, Beta(½, ½)) keep monotonicity, but the
  table then needs an incomplete-beta precompute at high precision, and its
  exactness is only as good as that precompute.
- **No bounds and no gradients.** Fréchet ranges (PyroLogi #17 §2) need
  the `lo`/`hi` bounds themselves. Those can also be tabled, per `(K, N)`,
  when a real downstream claim needs them. A table is piecewise constant,
  so it gives no gradient.

### 3.5 When the exp/log path is still needed

- **Relaxed training.** Gradients need smooth functions: `logsumexp` for
  ∃/∀, sigmoid thresholds.
- **Evidence in bits.** Sums of log-likelihood ratios from several
  sources. Ratios precomputed per source can be tabled; learned or
  continuous ones can't.
- **Softmax/Boltzmann scoring** over candidate folders, such as Track G's
  softmax over encoder scores.
- **Learned thresholds or Mass,** and fractional counts.

## 4. exp, log and the logistic function

- **Definition:** σ(x) = 1/(1 + e^(−x)) = e^x/(1 + e^x). Its inverse is the
  log-odds, logit(p) = log(p/(1 − p)).
- **Bits:** log-odds in bits are logit(p)/ln 2 = log₂(p/(1 − p)), and the
  base-2 logistic p = 1/(1 + 2^(−b)) maps bits back to probability. That
  form uses `ex2` directly. A uniform guess among 2,288 folders starts at
  about −11.2 bits; the top-10 set at about −7.8 bits.
- **The reciprocal:** flipping the odds to their reciprocal flips the sign:
  logit(1 − p) = −logit(p) and σ(−x) = 1 − σ(x). "Likely doesn't belong" is
  "likely belongs" mirrored.
- **[John] "a logistic is essentially two saturated exponentials."** Yes:
  - for x ≪ 0, σ(x) ≈ e^x;
  - for x ≫ 0, 1 − σ(x) ≈ e^(−x);
  - the two meet at σ(0) = ½.

  The overflow-safe form uses exactly that split **[dot]**: compute
  t = e^(−|x|), which is in (0, 1], then select 1/(1 + t) for x ≥ 0 and
  t/(1 + t) for x < 0. Both arms are safe to evaluate, which matters on a
  GPU where both sides of a select run.
- **Saturation (measured, NumPy float32), by formula:** with
  1/(1 + e^(−x)), σ rounds to 1.0 from x ≈ 16.64, because 1 + e^(−x)
  rounds to 1 there: an intermediate rounding effect, not a property of σ
  **[dot]**. On the negative side the stable form follows e^x down to
  about −87.3 with FTZ and about −104 with subnormals. So near certainty on
  the "true" side is lost first. Wires that must resolve near-certain
  claims should carry log-odds, not probabilities, and compute
  log σ(x) = −softplus(−x) rather than log(σ(x)).
- **softplus:** softplus(x) = log(1 + e^x) = max(x, 0) + log1p(e^(−|x|)) is
  a smooth version of the ReLU inside `reglu`. It ties the pieces
  together: σ(x) = e^(x − softplus(x)), and logaddexp(a, b) =
  max(a, b) + softplus(−|a − b|).
- **softmax and Boltzmann:** softmax over two choices is σ of the
  difference, softmax([a, b])₁ = σ(a − b). In general p_i ∝ e^(s_i/τ) is a
  Boltzmann distribution, and τ·logsumexp(s/τ) is its log-partition scaled
  by the temperature, the negative free energy for energies E = −s
  **[dot]**. It tends to max(s) as τ → 0. That limit is why relaxed mode
  recovers the exact logic: ∃ is a logsumexp and a counting threshold is a
  sigmoid. The sigmoid becomes the hard comparison only because of the
  half-count margin (or an explicit rule for ties), since σ(0) stays ½.
- **The relaxed table gate:** the hard rule `K ≥ Kmin(N)` relaxes to
  σ((K − Kmin(N) + ½)/τ_c), and its mirror `K ≤ Kmax(N)` to
  σ((Kmax(N) − K + ½)/τ_c) **[dot]**, the same half-count form that
  `soft_count_sides` already uses. Where the table holds a sentinel (no
  `K` qualifies), the relaxed bit is masked to exactly 0; otherwise it
  would leak a nonzero score at finite τ. This is a surrogate gradient in
  `K` at fixed `N`. It is not the Beta posterior probability, and the
  lookup in `N` is not differentiable. Its use is that training can drive
  the gate with one sigmoid on an integer margin and no Beta function on
  the device.

## 5. Plan

Order kept as reviewed **[dot]**, exact rational table first.

1. **Table gate (built):** a Prolog generator for `Kmin`/`Kmax` by exact integer
   arithmetic, keyed by the full policy, cap 2,000. Lowering to
   `index_read` + `boolean` with the checks of 3.3. Parity against dumped
   `soft_verdict/3` verdicts on synthetic counts (no PyroLogi code in
   UnifyWeaver), with the tie test of 3.2. CPU only, so it suits a cloud
   session.
2. **Real-mode ops (built, 2.6):** `exp`, `log` and the rest of 2.1 in the NumPy and
   JAX evaluators, the domain rules and `eval_error` of 2.5 with pinned
   boundary inputs, and the tolerances of 2.4. CPU only.
3. **PTX lowering (built, 2.8)** with `accuracy(full | fast)`, measuring
   instructions, FTZ, latency and error on the GTX 1660 SUPER. GPU, so John's PC.
4. **Move `relaxed_logic.py` onto the IR ops** (logsumexp, sigmoid), after
   value and derivative checks, so relaxed mode becomes IR rather than
   hand-written JAX. **Built as an opt-in module, 2.7.** CPU only. Switching
   the default is open.

## Settled in review [dot]

- `eval_error` is its own terminal status, not a code under `bad` (2.5).
- Tolerances are per-op targets plus per-output bounds declared before
  testing, not a running sum of ulps (2.4).
- Cap 2,000 to start. Above it is `incomplete`, which the host may decide;
  malformed counts are `bad` (3.3).
- PyroLogi could later offer an exact rational verdict path beside the
  float one, rather than silently changing what the float policy means.

## Open questions

1. Which composites should each backend run natively, and which through
   their reference definitions? All of them run through the stable forms, on
   PTX too, and are well inside the limits (2.6, 2.8). Nothing so far needs a
   native version.
2. How far should the cap grow? The precompute is under a second at
   30,000 (3.4); parity with soft verdicts was checked up to 2,000.
3. When should `relaxed_circuits` become the default (2.7)? Declared input
   ranges could remove more checks, and a GPU may weigh them differently.
