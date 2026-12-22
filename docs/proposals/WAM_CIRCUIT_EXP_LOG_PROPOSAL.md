<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Proposal: exp and log in the Circuit IR, and the table gate

**Status:** proposal, no code. **[John]** marks John's ideas, **[dot]** dot's,
**(measured)** what was run for this note, **(inferred)** what comes from
documentation or reasoning and still needs measuring. **Open:** questions
for review.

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
   with one `index_read` and decides with two integer comparisons, exactly,
   with no new primitive.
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
  - `expf`/`logf` (full accuracy): the CUDA guide lists maximum errors of
    about 2 ulp for `expf` and 1 ulp for `logf`. They are a short sequence
    of range reduction, FMAs and one SFU instruction.
  - `__expf`/`__logf` (fast intrinsics, `-use_fast_math`): SFU-based;
    `__expf`'s error grows with |x|.
- **Throughput:** the SFU runs at a fraction of the FP32 rate (for example
  16 vs 64 results per clock per SM on several architectures). A few
  exp/log per row are unlikely to matter next to the table reads that
  dominate today's kernels, but that is a guess to measure on John's GTX
  1660 SUPER.
- **float64** runs at about 1/32 rate on that card, so device float64 is not
  worth it; float64 stays in the reference.
- **JAX/XLA** uses its own approximations for `exp` and `log`, so results
  can differ from NumPy and CUDA in the last ulp or two.

**Proposed:** an attribute `accuracy(full | fast)`, default `full`, so a
circuit asks for the SFU shortcut explicitly.

### 2.4 Parity is to a tolerance

- Exact mode's bit-for-bit parity can't hold: backends differ in the last
  bits. Real-mode parity compares each output to the float32-rounded
  reference within a declared error: a few ulps per op, plus an absolute
  floor where the value is near 0 (for example `log` near 1).
- Decisions taken from real wires follow the rule the relaxed tests already
  use: a decision must match only where the reference lies outside the
  error band around the threshold; inside it the case is reported as
  ambiguous, not as a pass or a failure.
- **Open:** a fixed per-op ulp budget added along the expression, or one
  tolerance per output measured on test inputs?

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
and NaN comparisons in the cell comparator (#4522). Proposed rules:

1. **Default = SWI's default flags.** `log` of a non-positive number and an
   overflow set a row status, `eval_error` with a code, exclusive like
   `bad` and `incomplete`. The value wire carries 0 so nothing downstream
   sees NaN or inf. Underflow gives 0, as in SWI.
2. **The float32 range is part of the spec.** float32 `exp` overflows above
   x ≈ 88.72 and reaches 0 below x ≈ −103.97 (subnormals from −87.34)
   **(measured, NumPy)**, far inside float64's range. The Prolog reference
   checks the float32 limits too, so device and reference raise the same
   error except within a few ulps of the limit.
3. **Extended values only on request.** `-inf` is the natural identity of a
   masked `logsumexp`, so a circuit may declare `extended(neg_inf)` for
   that use, as `relaxed_logic.soft_max` already does while guarding
   against `inf − inf`. NaN is never allowed, under any option.
4. **Real wires never feed the hard gate's presence bit.** This is A7's
   rule and dot's caution from #4521: soft values may weight defaults but
   never soften hard evidence.

## 3. The table gate (proposed default for hard gating)

### 3.1 The rule

**[John]** (Dec 20) "likely belongs" means more than 95% posterior chance
that P(belongs) ≥ 0.75. "Likely doesn't belong" means more than 95% chance
that P < 0.25. Anything else is unknown. The posterior is a Beta fitted to
held-out counts (`soft_verdict/3`, Beta(1,1) by default). **[John]** prefers
statements about sets, like "the right folder is likely in the top 10"; the
held-out calibration tested "likely in the top 50".

### 3.2 Why a table of thresholds works

- For integer priors, `Pr(p ≥ x)` under Beta(A0 + K, B0 + N − K) equals
  `Pr(Binomial(N + A0 + B0 − 1, x) ≤ K + A0 − 1)`. For fixed `N` it rises
  with `K`.
- So for each `N` there is a smallest `Kmin(N)` with "likely" and a
  largest `Kmax(N)` with "unlikely". The verdict is
  `K ≥ Kmin(N)` → likely, `K ≤ Kmax(N)` → unlikely, otherwise unknown.
  When no `K` qualifies, the sentinel is `Kmin = N + 1` or `Kmax = −1`.
- With rational thresholds (3/4, 1/4, 19/20) and integer priors, the table
  can be computed with **exact integer arithmetic**: for Beta(1,1),
  "likely" is `20 · Σ_{j≤K} C(n,j) 3^j > 19 · 4^n` with `n = N + 1`. The
  table is then exact, and the float64 `soft_verdict/3` is the approximation.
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
Kmin_N = index_read(kmin_table, N)       % after the check 0 =< K =< N =< cap
Kmax_N = index_read(kmax_table, N)
for     = boolean(ge(K, Kmin_N))
against = boolean(le(K, Kmax_N))
```

- These are today's primitives. The two bits go straight into the
  two-channel gates of #4536.
- `N > cap`, or a count out of range, sets `incomplete` or `bad` as A4 and
  S1 already do. An invalid count must not alias a valid row (PyroLogi
  #17).
- Set claims ("in the top 10", "in the top 50") use the same table. Only
  the counts change, since `K` counts held-out hits at that k.

### 3.4 Recommendation: the table is the default for hard gating

Reasons:

- **Exact.** It matches an integer reference bit for bit, so the hard gate
  keeps exact-mode parity. That is what the gate is for: the presence bit
  and the hard verdicts must not depend on rounding.
- **No new primitive.** It runs on every backend now, the PTX lowering
  included.
- **Cheap.** One read and two compares per claim, against an O(N) log-space
  sum per claim on the exp/log route.
- **Stable.** The table depends only on the claim policy: `Low`, `High`,
  `Mass` and the prior. New counts, new data or a different k reuse it.
  (PyroLogi #17 kept device-side quantiles for counts that change on the
  device in a training loop; with a threshold table changing counts need
  no recompute.)

Limits:

- **Recompute** whenever the policy changes. That means one table per
  policy, keyed by the policy, never shared by accident.
- **Size.** 2 × (cap + 1) integers. A cap of 10^6 is 8 MB in int32
  (inferred, simple arithmetic). Above the cap: `incomplete`, or the host
  decides.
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

  The overflow-safe form uses exactly that split. For x ≥ 0 compute
  1/(1 + e^(−x)); for x < 0 compute e^x/(1 + e^x). Either way exp only
  ever sees a non-positive argument, so it never overflows.
- **Saturation is lopsided in float32 (measured):** σ(x) rounds to 1.0 from
  x ≈ 16.64, but approaches 0 smoothly down to about x ≈ −88. Near
  certainty on the "true" side is lost long before the "false" side. So
  wires that must resolve near-certain claims should carry log-odds, not
  probabilities, and compute log σ(x) = −softplus(−x) rather than log(σ(x)).
- **softplus:** softplus(x) = log(1 + e^x) = max(x, 0) + log1p(e^(−|x|)) is
  a smooth version of the ReLU inside `reglu`. It ties the
  pieces together: σ(x) = e^(x − softplus(x)), and logaddexp(a, b) =
  max(a, b) + softplus(−|a − b|).
- **softmax and Boltzmann:** softmax over two choices is σ of the
  difference, softmax([a, b])₁ = σ(a − b). In general p_i ∝ e^(s_i/τ) is a
  Boltzmann distribution, and τ·logsumexp(s/τ) is its free energy (the
  log-partition function), which tends to max(s) as τ → 0. That limit is
  why relaxed mode recovers the exact logic: ∃ is a logsumexp, a counting
  threshold is a sigmoid, and both turn into max and a hard comparison as
  τ → 0.
- **The relaxed table gate:** the hard rule `K ≥ Kmin(N)` relaxes to
  σ((K − Kmin(N) + ½)/τ_c), the same form `soft_count_sides` already uses.
  So training can use the table gate with one sigmoid on an integer margin,
  with no Beta function on the device.

## 5. Plan

1. **Table gate:** a Prolog generator for `Kmin`/`Kmax` by exact integer
   arithmetic, keyed by policy. Lowering to `index_read` + `boolean`.
   Parity against dumped `soft_verdict/3` verdicts on synthetic counts
   (no PyroLogi code in UnifyWeaver). CPU only, so it suits a cloud
   session.
2. **Real-mode ops:** `exp`, `log` and the rest of 2.1 in the NumPy and
   JAX evaluators, the domain statuses of 2.5, and parity with SWI to a
   tolerance. CPU only.
3. **PTX lowering** with `accuracy(full | fast)`, plus a throughput and
   error measurement on the GTX 1660 SUPER. GPU, so John's PC.
4. **Move `relaxed_logic.py` onto the IR ops** (logsumexp, sigmoid), so
   relaxed mode becomes IR rather than hand-written JAX.

## Open questions

1. Per-op ulp budget or per-output measured tolerance (2.4)?
2. Should `eval_error` be a new status or a code under `bad`?
3. Default cap for the table, and the behaviour above it (`incomplete` or
   host fallback)?
4. Should PyroLogi's `soft_verdict/3` itself move to exact rational
   arithmetic, so the reference and the table are the same computation?
