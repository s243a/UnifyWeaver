# Proposal: Number representation in the WAM circuit (residue and digit phases)

Status: Draft / discussion
Implementation checklist: [docs/WAM_CIRCUIT_STATUS.md](../WAM_CIRCUIT_STATUS.md)
Parent: [WAM_CIRCUIT_IR_PROPOSAL.md](WAM_CIRCUIT_IR_PROPOSAL.md) (A3, A4, A8, A9, A13; section A14 points here)

## Summary

Today every number in the circuit (heap values, addresses, `P`, counters,
interned constant IDs) is a single FP32 scalar, exact because every value
stays on the integer grid (the exact-mode arithmetic contract). That is the
right representation for exact mode. It is fragile everywhere else:

- **Smoothed and learned modes (A3, A1 Experiment 2).** A single scalar
  has a margin of ±0.5: an error of half a unit turns one value into its
  neighbour, and errors accumulate around the inner (vector) loop.
- **Low-precision deployment.** Integers are exact only up to 2,048 in
  fp16 and up to 256 in bf16. int8 is coarser still. A phone-class target
  would break scalar addresses quickly.

This proposal adds **noise- and quantization-resistant number
representations, selected per value class by the compiler**. Each number
becomes a set of cos/sin pairs (phases). Two layouts are proposed:

- **Coprime residue phases:** one pair per pairwise-coprime modulus, each
  showing x mod mₖ. Every pair can be cleaned up independently. Proposed
  as the first default to test for internal values (addresses, `P`,
  counters).
- **Digit phases:** one or more pairs per digit, read like the hands of an
  analog clock. Digits can be read out as text with one lookup each.
  Proposed for text-facing values, with the slower hands' cleanup
  conditioned on the decoded lower digits.

The exact single-scalar representation stays the default and the
reference. Phase layouts are options to be tested against it, not
replacements for the exact WAM. Layout, cleanup coupling, check
components and sizes are independent compiler settings (see "Layout
settings and defaults").

The working hypothesis is that redundant phase codes are the better
representation for training beyond the WAM (letting the network depart
from exact WAM semantics, A1 Experiment 2). That is to be tested, not
assumed.

## The digit-phase code

**Components.** Component *k* has a fixed period pₖ = baseᵏ (default base
10: periods 10, 100, 1,000, ...) and so a fixed frequency
ωₖ = 360° / pₖ per unit of *x*. A value *x* sets each component's angle:

  angleₖ = ωₖ · x (+ an optional fixed offset)

Each component is stored as a pair (cos angleₖ, sin angleₖ), not as a raw
angle, so it has no jump at 360° → 0°.

**The frequencies are part of the layout; the number lives in the phases.**
Think of each component as an oscillator with *x* as time: all start at
their starting phase when *x* = 0, and each unit of *x* advances component
*k* by ωₖ.

| Component period | Turns per unit of x | Shows |
|---|---|---|
| 10 | 36° | the ones digit |
| 100 | 3.6° | the tens digit, plus a fraction from the ones |
| 1,000 | 0.36° | the hundreds digit, plus a fraction from tens and ones |

**The clock picture.** The period-10 component is the minute hand: it
shows its digit exactly. Each slower component is like an hour hand,
pointing *between* its digits by an amount set by the lower digits.

**Order component (optional).** Phases wrap, so on their own they cannot
compare values for order. For values that need `<` (addresses in bounds
checks, arithmetic values), an optional extra component uses period 2N
for a range of N values. Its angle increases across the configured range
without crossing a wrap boundary. This is a coarse order hint, not a
replacement for the slowest digit component or an exact comparator.

**Example: x = 47, range 0–99, base 10, with the order component.**

| Component | Angle |
|---|---|
| period 10 | 47 × 36° = 1,692° ≡ 252° |
| period 100 | 47 × 3.6° = 169.2° |
| order (period 200) | 47 × 1.8° = 84.6° |

## Components per digit (the compiler option)

With **C components per digit**, digit level *k* is represented by C
cos/sin pairs instead of one. The extra C − 1 components add redundancy.
Two kinds are worth comparing:

- **Replicas with distinct fixed offsets** (same period, angles shifted by
  360°/C·j): averaging the decoded angles reduces independent noise by
  about 1/√C, and a disagreeing replica flags an error.
- **Neighbouring coprime periods** (for example 10 and 9 at the ones
  level): residue-style independent views of the same value, which allow
  error detection, and with enough of them correction.

Which kind works better is an experiment (see Evaluation).

These replicas are the digit layout's redundancy option. Coprime periods
are developed into a layout of their own below.

## Layout settings and defaults

Four settings are **independent compiler choices**. They are not
corrections applied to the same encoding: conditioning, for example, only
exists in the digit layout.

| Setting | Choices | Applies to |
|---|---|---|
| **Layout** | coprime residue phases, or positional digit phases | every phase-coded value |
| **Cleanup coupling** | conditioned on the decoded lower digits, or independent | digit layout only; residue components have no slow or fast hands and are always independent |
| **Check components** | 0, 1, 2 extra moduli (residue layout); replicas per digit (digit layout) | both |
| **Overflow** | trap (report `incomplete`), or wrap at a declared modulus | both; wrap only for explicitly modular counters |

**Compiler option.**

```prolog
number_encoding(scalar)                % default: exact mode, the reference
number_encoding(phase(Options))
%   layout(residue | digit)            default: per value class (table below)
%   moduli(auto | [M1, M2, ...])       residue layout; auto = sized by the rule below
%   check_moduli(N)                    residue layout; default 1 (detect one bad residue)
%   base(B)                            digit layout; any integer >= 2, 10 or 16 recommended
%   cleanup(conditioned | independent) digit layout; default conditioned
%   components_per_digit(C)            digit layout; C - 1 offset replicas per digit
%   order_hint(Bool)                   optional half-turn order hint (a hint only)
%   overflow(trap | wrap(Modulus))     default trap
```

The option can be given per program and overridden per value class. The
compiler derives sizes from the value's declared range, `grid(Lo, Hi)`.

**Suggested defaults per value class.**

| Value class | Needs | Layout | Cleanup | Checks | Overflow |
|---|---|---|---|---|---|
| Addresses, heap_top, struct_ptr, P | equality, +1, bounds | coprime residues | independent | 1 check modulus + range check | trap |
| Counters (t_eff, t_loop, A10) | +1, comparison with budgets | coprime residues | independent | 1 check modulus + range check | trap (wrap only if declared modular) |
| Constant IDs (interned atoms) | equality only | coprime residues; or embeddings (see Alternatives) | independent | 1 check modulus | trap |
| Arithmetic values (`is/2`, later), anything read out as text | +, ×, comparison, readable text | base-10 digit phases | conditioned | optional replicas | trap, or a declared arithmetic policy |
| Tags, flags (small fixed sets) | equality | one-hot (see Alternatives) | — | — | — |

**Why conditioning is the default for digit phases (precision).** A
component's angle is ω·x, so the fastest hand always shows the least
significant digit; the slow hands are the sensitive ones. Read directly,
an angle error δ on the period-1,000 hand is a numeric error of about
δ × 1,000 / 360. Conditioning removes that: once the lower digits are
subtracted, the slow hand only has to land in the right sector, with the
same ±180°/b margin as every other digit. The cost is depth: digits are
decoded one after another, fine to coarse, while independent residue
cleanup runs in parallel. **If the lower digits are ambiguous, defer to
exact state rather than snapping a slower hand on a guess.**

**Residues fail abruptly, so check components matter.** Digit phases
degrade gracefully: a small error in the fast hand is a small numeric
error. With residues, a single wrong residue makes Chinese Remainder
Theorem reconstruction return an unrelated value. The default therefore
includes a check modulus, and the moduli must be chosen so that the check
gives a guarantee:

- **Detection rule.** Choose the moduli so that, after dropping any one
  of them, the product of the rest still covers the declared range. Then
  two different in-range values differ in at least two residues, so any
  single wrong residue is detected.
- **Example for 0–999:** primary moduli 7, 11, 13 (product 1,001) plus
  check modulus 17. Dropping any one leaves a product of 2,431, 1,547,
  1,309 or 1,001, all at least 1,000. An exhaustive check over every pair
  of values in 0–999 confirms that all differ in at least two of the four
  residues.
- **Detection is not correction.** One check modulus tells you a residue
  is wrong, not which one. On detection, fall back to exact state.
  Correcting one wrong residue needs two check moduli (Chinese
  remaindering with errors; see Goldreich, Ron and Sudan, 1999).
- Note that 9 × 10 × 11 = 990 does not cover 0–999: the product must
  cover the range.

## Sizing: the compiler rule

Separate two questions: how many values a state must represent (the
declared range), and how tightly values can be packed into one phase pair
and still be told apart. Combining components extends the range; a larger
base or modulus saves wires but puts neighbouring values closer together.

Both layouts are sized from one measured quantity, **L**, for a given
precision and chunk length: the top of the **contiguous** passing range
of alphabet sizes that starts at 1, from an exhaustive one-pair
rotate+cleanup sweep (Evaluation 3 / the rotating-counter first slice).
Pass/fail is not monotone in size (int8: 380 fails while 381 passes), so
L is not “the largest passing size”. Isolated passes above the first
failure are observations only and are not used for sizing. Apply the
safety factor inside that contiguous range. If the contiguous range runs
to the sweep cap with no failure, the reported figure is where the sweep
stopped, not a measured limit.

- **Digit layout:** base b ≤ L (with a safety factor), components
  ⌈log_b(range)⌉. Among bases with the same number of components, prefer
  the smaller base, which has more margin. Example: 0–999 needs three
  pairs in base 10 and in base 16, so base 10 is preferred; 0–4,095 needs
  four pairs in base 10 but three in base 16, so base 16 saves a pair if L
  supports 16 levels.
- **Residue layout:** pairwise-coprime moduli, each ≤ L, whose product
  covers the range, plus check moduli chosen by the detection rule above.
  Count the check moduli, and the cost of decoding and exact fallback, in
  the budget.
- **Choice:** the layout with the fewest wires that meets the reliability
  target over a chunk; on a tie, the one with more margin.

The base is discussed under "Choice of base" below.

## Choice of base

The base is part of the compiler option, chosen per value class.

**Phases do not depend on the base a number was written in.** A component's
angle is ωₖ·x. A number written in decimal, x = Σ dᵢ·10ⁱ, gives
angleₖ = Σ dᵢ·(ωₖ·10ⁱ): each decimal digit adds a fixed rotation to every
component, whatever its period. So converting between bases is cheap and
carry-free inside phase space. The base matters for only two things:

- **Digit-by-digit decoding.** The periods must be powers of the base for
  the fine-to-coarse subtraction to land on sector centres.
- **Readability**, for people and for matching numbers in text.

**Base 16.**
- For: table sizes and grids are powers of two; conversion to and from
  machine integers is bit slicing; digits match int4 chunks.
- Against: the noise margin per digit drops from ±18° (base 10) to
  ±11.25°. That is still far above int8 error (about 0.45°), and the
  components-per-digit option can make up the difference.
- The code's values are cos/sin floats in either base, so hardware does
  not see binary digits; the alignment helps mainly at conversions.

**Base 10.** Matches numbers in text and how the encoder's tokenizers
split them, and is easy to inspect. Above all, it is **directly readable
by lookup**: each decoded digit maps to its character with one table read
(`index_read`), so the circuit, or a learned decoder, can write a number
out as decimal text itself.

**The asymmetry between reading in and reading out.**
- *In:* converting decimal text into phases is cheap in any base (a sum
  of per-digit rotations, above).
- *Out:* writing decimal text from base-10 digits is one lookup per digit.
  From base-16 digits it needs a real base conversion (repeated division
  by 10), either on the host or as extra circuitry.

So base 10 is the better choice for any value that is read out as text,
not only for values that arrive as text.

**Translation layer.** Mixing bases needs translation only at the text
boundary: numbers arriving from the encoder, and numbers leaving as text
feedback. That boundary is the outer loop, which runs on the host and is
not differentiable (Theory item 5), so converting through exact integers
there is cheap. Inside the circuit nothing is translated.

**The base is a compiler setting, with 10 and 16 as the recommended
choices.** The compiler suggests a base for each value class (table
below), and the user can override it per program or per value class with
`base(B)`. **Any integer base B ≥ 2 is allowed**; 10 and 16 are the
recommended ones, since they cover the two cases that matter: text-facing
values and machine-facing values. The general trade-off when choosing
another base: a larger base needs fewer components (about log_B of the
range) but has a smaller margin per digit (±180°/B); a smaller base needs
more components but tolerates more noise per digit. When an override puts a
value that is read out as text in base 16, the compiler notes that
writing it as decimal will need a base conversion on the host.

**Suggested bases, where the digit layout is used.** Internal values
default to the residue layout (see "Layout settings and defaults"), which
has no base. When a value class uses the digit layout, the suggested base
is:

| Value class | Base | Why |
|---|---|---|
| Arithmetic values (`is/2`, later), and any value read out as text | 10 | come from and go back to text; readable by one lookup per digit |
| Internal values, if overridden to the digit layout | 16, or as the sizing rule picks | internal only; sized in powers of two; need +1, equality, bounds |

The sizing rule ("Sizing: the compiler rule") makes the final choice from
the declared range and the measured L.

WAM addresses and user arithmetic rarely combine, so values of different
bases seldom need to meet. Where they do, convert through the exact
integer at a snap point, or by summing per-digit rotations as above.

## Operations

The IR has no sine or cosine primitive, and none is needed:

- **Encode a known integer:** an `index_read` from a precomputed constant
  table holding the cos/sin values for each digit position. Encoding from
  text (the encoder) maps number tokens digit by digit onto the same
  components.
- **Increment / add a constant:** each component rotates by a fixed angle.
  A rotation is a 2×2 linear map, so this is one `affine` per component.
  **No carry logic:** adding 1 to 9 turns the period-10 component from
  324° to 360° = 0°, while the period-100 component has been advancing by
  3.6° all along. The carry is already in the slower component, as with an
  hour hand.
- **Add two encoded numbers:** angles add, so each component multiplies as
  a complex number: four wire products plus an `affine`. A signed product
  needs two `reglu` (relu(g)·v − relu(−g)·v), because `reglu` gates on the
  positive part only.
- **Equality:** decode both and compare digits, or threshold the dot
  product of the two codes.
- **Comparison (<):** use the half-turn hint only when the two certified
  angle intervals are disjoint and ordered within the same unwrapped
  range. If the intervals overlap, the codes tie, or no reliable bound is
  available, compare the decoded integers (or use exact state if decoding
  is itself ambiguous). Resolve the comparison before it selects a branch
  or an address. A later snap cannot undo a wrong branch.

**Decoding (fine to coarse).** Read the fastest component first, then
subtract what it contributes from the slower ones:

1. Period 10: snap the angle to the nearest multiple of 36°, giving the
   ones digit d₀. For x = 47: 252° = 7 × 36°, so d₀ = 7.
2. Period 100: subtract d₀ × 3.6° (25.2°) from 169.2°, leaving 144° =
   4 × 36°, so d₁ = 4.

Every level is then read at a full 36° per digit. Reading a slow component
directly, without the subtraction, would put its digit on a sector edge
whenever the lower digits are high (an hour hand at 2:59). Snapping a
level is `affine` (dot products with the b codewords) plus comparisons,
all existing primitives.

**Exactness.** cos/sin values are not integers, so phase arithmetic is not
exact in FP32: rotations accumulate rounding error. Phase mode therefore
does not satisfy the exact-mode arithmetic contract. Its correctness
contract is instead: **after snapping, the decoded integer equals the
exact WAM value.** Parity with the reference WAM is checked on decoded
values at snap points and on decisions that consume a decoded value
before a snap.

**Overflow is a compiler policy, not a property of the phases.** With
D base-b digit phases the code repeats after b^D; with coprime periods
it repeats after their product. For three decimal digits, 999 + 1 has
the same digit phases as 0. Only explicitly modular counters may wrap,
at their declared modulus. For bounded WAM values such as `P`,
addresses, and `heap_top`, check the exact or reliably decoded arithmetic
result against the declared range *before* wrap can affect a read,
write, or branch. Preserve any declared sentinel within that range.
An out-of-range result must stop the step (for example, report
`incomplete` under the WAM boundary contract), not alias a valid zero.
If the result cannot be resolved, defer to exact state. Arithmetic terms
need their own policy (for example, widen or fall back to exact host
arithmetic), not implicit wrap.

## Noise and quantization margins

- Once the lower digits are known and their offset removed, a base-b
  digit has angular margin ±180°/b (±18° for base 10). This does not
  mean the stored slower hand only has b possible angles.
- The full-range order hint separates adjacent values by 180°/N, giving
  a nearest-code margin of only 90°/N. At N = 1,000, angles are 0.18°
  apart. With symmetric int8 storage `round(127 × component)`, 81 and
  82 both encode as (123, 32). This is a collision even with no injected
  noise; the digit decoder's larger margin does not protect this hint.
- Replicas only reduce noise to the extent that their errors are
  independent. Repeating the same deterministically quantized pair does
  not repair a collision. Extra residue components can support validation
  against a restricted range or redundant check moduli.
- Measure drift between cleanups, including repeated quantized
  rotations. A single quantization at encoding is not the same test.

## Two levels of cleanup

1. **Inside a chunk: optional learned cleanup.** Keep the proposed
   one-hidden-layer MLP as a hypothesis, with a hand-designed cleanup
   reference. Compare two layouts:
   - **Coupled digit phases.** Period 10 has 10 angles, but period 100
     has 100: at 47 the slower hand includes a 7 × 3.6° offset. Snapping
     that hand independently to one of 10 angles erases the offset and
     changes the next carry. Either snap only the fastest hand angularly
     and limit slower cleanup to radius (which does not fix angular
     drift), or condition the slower snap on the decoded lower digits:
     remove their offset, snap to b bins, and add the offset back.
   - **Coprime residue phases.** With pairwise coprime periods such as
     9, 10, and 11, each pair occupies its own modulus's discrete angles.
     It can be snapped independently to its nearest residue, and adding
     a constant still rotates each pair. Reconstruct the integer with
     the Chinese Remainder Theorem at the boundary: these three moduli
     distinguish 990 values modulo 990, not 1,000. Choose enough capacity
     for the declared range. CRT does not supply numeric order or
     overflow on its own. Nor do the minimal moduli detect every wrong
     residue: each residue tuple decodes to a value modulo the product.
     Use a range check or genuinely redundant moduli if detection is a
     goal.
2. **At chunk boundaries: the hard snap with the WAM teacher (A8, A9).**
   The state is decoded to exact integers, checked, and re-encoded.

Small digit or residue alphabets make local cleanup worth testing.
The cost and accuracy of conditioning, decoding, and the learned
cleanup should be compared rather than assumed.

## Alternatives considered

| Representation | Equality | +1 | < | Noise / quantization | Learning | Verdict |
|---|---|---|---|---|---|---|
| **Single FP32 scalar** (current) | direct | `affine` | direct | ±0.5 margin; breaks in fp16 above 2,048, bf16 above 256 | gradients fine, but no margin to absorb drift | keep for exact mode (default) |
| **Binary / positional bits** (one component per bit) | per bit | needs a carry chain (depth grows with width) | bit by bit | good margin per bit | carries are discrete and hard to smooth | possible for small fixed-width values; the carry chain is the drawback |
| **Gray code** | per bit | carry-like logic | awkward | one bit changes per +1, which limits damage | still discrete | no clear gain over phases |
| **Residue number system** (x mod coprime moduli) | per component | per component, no carries | hard (needs full decoding) | redundant moduli give error correction | discrete residues | its carry-free property is kept: coprime redundancy is one of the two phase-redundancy options |
| **One-hot** | direct | a shift | direct | very robust | well studied | only for small sets (tags, flags); size grows with the range |
| **Thermometer code** | direct | a shift | direct | robust, monotone | smooth | small ranges only; size grows with the range |
| **Learned embeddings** (a vector per value, nearest-neighbour decoding) | nearest neighbour | no arithmetic structure | none | robust if codes are spread | learned | right for symbols (atoms), not for numbers that need arithmetic |
| **Random Fourier features** (random frequencies) | nearest codeword | rotation | no | good | smooth | less interpretable than base-10 periods, and decoding is not digit by digit |
| **Logarithmic / floating-style codes** | approximate | awkward | direct | relative precision only | smooth | wrong fit: addresses and counters need exact integers |
| **Digit phases** (this proposal) | decode or dot product | rotation (`affine`), no carries | coarse hint + decoded or exact fallback | ±180°/b after conditioning; measure int8 drift | smooth, bounded | proposed for smoothed, learned and low-precision modes |

Two hybrids are part of the design rather than alternatives to it:

- **Phases for numbers, embeddings for symbols.** Interned atom IDs have
  no meaningful order or arithmetic, so in learned modes they can be
  embedding vectors decoded by nearest neighbour, linking to the text
  encoder ([WAM_CIRCUIT_ENCODER_PROPOSAL.md](WAM_CIRCUIT_ENCODER_PROPOSAL.md)).
- **One-hot for tags and flags.** The four cell tags and the status flags
  are small fixed sets.

## Relation to training beyond the WAM

The hypothesis is that a redundant phase code (C > 1) suits learning
better than a scalar:

- components are bounded and smooth, so gradients behave;
- redundancy gives the network room to drift slightly without changing
  the decoded value;
- the cleanup MLP and the consistency between levels and replicas give
  training a repair signal.

It is tested by the experiments below, alongside the A1 experiments.

## Evaluation

1. **Exact parity after decoding.** For every program the scalar mode
   supports, phase mode with each C gives the same decoded state as the
   reference WAM at every snap point.
2. **Noise sweep (with the A3 noise baseline).** Inject noise at
   temperature σ, and compare chunk agreement with the WAM teacher for:
   scalar; residue phases with 0, 1 and 2 check moduli; digit phases with
   C = 1, 2, 3 (replicas).
   Specify where noise enters, before or after the weights (A3).
3. **Quantization sweep.** Run the same programs with state stored in
   fp16, bf16 and int8; measure agreement and the largest safe chunk
   length k for each representation. Start with one bounded counter and
   repeated rotations, without the MLP, then compare coupled and residue
   cleanup against that baseline. Include ordinary carries (9 → 10,
   99 → 100), 999 + 1 under both wrap and trap policies, and int8 cases
   81 < 82, 82 < 81, and 81 < 81. Assert the branch taken before the
   next snap as well as the decoded state at the boundary.
   Compare the residue and digit layouts on the same bounded counter, at
   the same precision and the same wire budget, before adding any MLP.
   Count wrong decisions and exact fallbacks, not only wrong decodes.
   This run also measures L for the sizing rule.
4. **Learning.** In A1 Experiment 2 settings, compare scalar and phase
   representations on held-out generalization and on loss of WAM
   behaviour.
5. **Cost.** Wires, ops and wall-clock time per step for each
   representation, since C multiplies the state size.

## Implementation plan

1. **Standalone counter benchmark first** (see "First slice" below). It
   runs in plain NumPy, outside the Circuit IR evaluators, and measures L.
2. **Phase mode in the evaluators.** Both evaluators enforce the exact
   integer contract on every value, and cos/sin weights are not integers,
   so a phase circuit cannot run there today. Add an explicit evaluator
   mode in which the declared phase wires and their weights are float32,
   while every other wire (addresses after decoding, flags, code tables)
   keeps the exact-integer checks. The mode is chosen per circuit, never
   inferred, and parity is checked on decoded values at snap points
   (Evaluation 1).
3. **Spec and compiler option.** `number_encoding/1`, per-value layouts
   from grids and the sizing rule, encode tables, decoding, in the Prolog
   reference evaluator, then the NumPy backend (A13).
4. **Noise sweep** (Evaluation 2) and the full quantization sweep
   (Evaluation 3) on real step circuits.
5. **Cleanup MLP** for the inner vector loop: hand-built initialization,
   then trainable.
6. **Later:** arithmetic values for `is/2`, with the milestone that adds
   arithmetic.

## First slice: rotating-counter benchmark

A self-contained NumPy experiment (for example
`prototypes/wam_circuit_numbers/`, with a test under `tests/`). No Circuit
IR changes.

**Layouts, at an equal wire budget of 4 phase pairs for the range
0–999:**

| Layout | Pairs |
|---|---|
| residue phases, moduli 7, 11, 13 + check modulus 17 | 4 |
| base-10 digit phases, conditioned cleanup, plus one replica of the ones digit | 4 |
| base-10 digit phases, conditioned cleanup, plus the half-turn order hint | 4 |

Also run residues 7, 11, 13 without the check modulus (3 pairs) and base-10
digits without extras (3 pairs) as minimal baselines.

**Storage precisions.** After every rotation, store each component at
the chosen precision:
- fp32 and fp16: cast with NumPy;
- bf16: emulate by rounding the float32 bit pattern to its upper 16 bits
  (round to nearest, ties to even);
- int8: symmetric, `round(127 × component)`, clipped to [−127, 127].

**Procedure.** Start at a value, apply the +1 rotation k times (k in 1, 8,
64, 512), decode, and compare with the exact count. Sweep every start
value in the range. Do it twice: decoding only at the end of each chunk,
and with the hand-written cleanup (independent snap for residues,
conditioned snap for digits) after every step. No MLP.

**Decisions and overflow cases.** Ordinary carries (9 → 10, 99 → 100);
999 + 1 under the trap policy (must report overflow, never alias 0) and
under a declared wrap modulus; and the int8 order cases 81 < 82, 82 < 81,
81 < 81 using each layout's comparison rule. Check the decision taken
before the next snap, not only the decoded value.

**Measurements.**
- wrong decodes, wrong decisions, and exact fallbacks (detected errors
  handed to exact state) per layout, precision, k and cleanup setting;
- **L for each precision and chunk length k:** from an exhaustive
  one-pair rotate+cleanup sweep, the top of the contiguous passing range
  that starts at 1 (safety factor applied inside that range). Report the
  passing-size set as ranges for k = 64 and k = 512; report the largest
  observed pass only as an observation, not as L. Isolated passes above
  the first failure are not used for sizing;
- the reliability target for the sizing rule, for this slice: zero wrong
  decodes and zero wrong decisions over the full sweep, with exact
  fallbacks counted and reported separately.

**Output.** A results table in the PR description and a short results
section appended to this proposal. Fixed seeds for any randomness.

## First-slice results (rotating-counter benchmark)

Standalone NumPy run in `prototypes/wam_circuit_numbers/` (seed
`20261206`). No Circuit IR changes.

Size measurement uses an **exhaustive** sweep of every alphabet size up
to a per-precision cap. Pass/fail is **not monotone** in size (int8: 380
fails while 381 passes), so binary search is invalid. **L** is the top of
the contiguous passing range starting at 1 (for the tested int8 setup,
**L = 379** before the safety factor); **432** is the largest observed
pass, reported as an observation only. Isolated passes above the first
failure are not used for sizing. The fp32/fp16 value **1024** is where
the sweep stopped, not a measured limit.

### Passing sizes per pair (cleanup every step)

| Precision | k | Max tested | Passing ranges | Largest passing |
|---|---:|---:|---|---:|
| fp32 | 64 | 1024 | 1–1024 | 1024 |
| fp32 | 512 | 1024 | 1–1024 | 1024 |
| fp16 | 64 | 1024 | 1–1024 | 1024 |
| fp16 | 512 | 1024 | 1–1024 | 1024 |
| bf16 | 64 | 1024 | 1–683, 685–691, 693–694, 696, 698, 704, 752, 756, 758–760, 1008, 1016 | 1016 |
| bf16 | 512 | 1024 | 1–683, 685–691, 693–694, 696, 698, 704, 752, 756, 758–760, 1008, 1016 | 1016 |
| int8 | 64 | 512 | 1–379, 381–384, 386, 389–395, 397–400, 402, 404, 406, 413, 420, 424, 428, 432 | 432 |
| int8 | 512 | 512 | 1–379, 381–384, 386, 389–395, 397–400, 402, 404, 406, 413, 420, 424, 428, 432 | 432 |

### Compiler bases/moduli validation (7, 10, 11, 13, 17)

One-pair rotate+cleanup trials for the alphabets used by this slice's
layouts (residues 7, 11, 13, check 17; base-10 digits). All pass at every
precision for k = 64 and k = 512:

| Level | fp32 | fp16 | bf16 | int8 |
|---:|---|---|---|---|
| 7 | pass | pass | pass | pass |
| 10 | pass | pass | pass | pass |
| 11 | pass | pass | pass | pass |
| 13 | pass | pass | pass | pass |
| 17 | pass | pass | pass | pass |

### Sweep summary

Cell format: `wrong_decodes/wrong_decisions; fallbacks_in_range+fallbacks_bound; traps_phase+traps_host`.

- **Fallbacks** split in-range vs bound-crossing (`start+k ≥ 1000`).
- **Phase traps** are detected from the phase code (CRT out-of-range, order hint).
- **Host traps** are bound-crossing aliases that only an exact host range check can catch (also counted as wrong decisions until that check runs).

| Layout | Prec | k=64 end-only | k=64 every-step | k=512 end-only | k=512 every-step |
|---|---|---|---|---|---|
| res 7,11,13+17 | fp32 | 0/0; 0+63; 1+0 | 0/0; 0+63; 1+0 | 0/0; 0+511; 1+0 | 0/0; 0+511; 1+0 |
| res 7,11,13+17 | fp16 | 0/0; 0+63; 1+0 | 0/0; 0+63; 1+0 | 0/0; 0+511; 1+0 | 0/0; 0+511; 1+0 |
| res 7,11,13+17 | bf16 | 0/0; 0+63; 1+0 | 0/0; 0+63; 1+0 | 0/0; 0+511; 1+0 | 0/0; 0+511; 1+0 |
| res 7,11,13+17 | int8 | 0/0; 0+63; 1+0 | 0/0; 0+63; 1+0 | 0/0; 0+511; 1+0 | 0/0; 0+511; 1+0 |
| digit+ones replica | fp32 | 0/64; 0+0; 0+64 | 0/64; 0+0; 0+64 | 0/512; 0+0; 0+512 | 0/512; 0+0; 0+512 |
| digit+ones replica | fp16 | 0/64; 0+0; 0+64 | 0/64; 0+0; 0+64 | 0/512; 0+0; 0+512 | 0/512; 0+0; 0+512 |
| digit+ones replica | bf16 | 0/64; 0+0; 0+64 | 0/64; 0+0; 0+64 | 0/512; 0+0; 0+512 | 0/512; 0+0; 0+512 |
| digit+ones replica | int8 | 0/64; 0+0; 0+64 | 0/64; 0+0; 0+64 | 456/480; 32+32; 0+480 | 0/512; 0+0; 0+512 |
| digit+order hint | fp32 | 0/0; 0+0; 64+0 | 0/0; 0+0; 64+0 | 0/0; 0+0; 512+0 | 0/0; 0+0; 512+0 |
| digit+order hint | fp16 | 0/0; 0+0; 64+0 | 0/0; 0+0; 64+0 | 0/3; 0+0; 509+3 | 0/0; 0+0; 512+0 |
| digit+order hint | bf16 | 0/3; 0+0; 61+3 | 0/0; 0+0; 64+0 | 0/46; 0+0; 512+0 | 0/394; 0+0; 118+394 |
| digit+order hint | int8 | 0/63; 0+0; 1+63 | 0/63; 0+0; 1+63 | 456/479; 32+32; 1+479 | 0/511; 0+0; 1+511 |
| res 7,11,13 | fp32 | 0/63; 0+0; 1+63 | 0/63; 0+0; 1+63 | 0/511; 0+0; 1+511 | 0/511; 0+0; 1+511 |
| res 7,11,13 | fp16 | 0/63; 0+0; 1+63 | 0/63; 0+0; 1+63 | 0/511; 0+0; 1+511 | 0/511; 0+0; 1+511 |
| res 7,11,13 | bf16 | 0/63; 0+0; 1+63 | 0/63; 0+0; 1+63 | 0/511; 0+0; 1+511 | 0/511; 0+0; 1+511 |
| res 7,11,13 | int8 | 0/63; 0+0; 1+63 | 0/63; 0+0; 1+63 | 0/511; 0+0; 1+511 | 0/511; 0+0; 1+511 |
| digit base-10 | fp32 | 0/64; 0+0; 0+64 | 0/64; 0+0; 0+64 | 0/512; 0+0; 0+512 | 0/512; 0+0; 0+512 |
| digit base-10 | fp16 | 0/64; 0+0; 0+64 | 0/64; 0+0; 0+64 | 0/512; 0+0; 0+512 | 0/512; 0+0; 0+512 |
| digit base-10 | bf16 | 0/64; 0+0; 0+64 | 0/64; 0+0; 0+64 | 0/512; 0+0; 0+512 | 0/512; 0+0; 0+512 |
| digit base-10 | int8 | 0/64; 0+0; 0+64 | 0/64; 0+0; 0+64 | 456/480; 32+32; 0+480 | 0/512; 0+0; 0+512 |

At k = 512 for residue `7,11,13+17`, one bound crossing was trapped
directly (CRT value out of range, `traps_phase = 1`) and the other **511**
went to exact fallback through check disagreement (0 in-range fallbacks).
A check disagreement prevents a wrong answer but does not say whether the
cause was overflow or a corrupted residue, so the exact bounds check
stays. Checked residues remain the default to test, not a replacement for
the bounds check.

### Decision and overflow cases

All 55 checked cases passed: carries `9→10` and `99→100`; `999+1` under
trap and wrap; int8 order `81<82`, `82<81`, `81<81`. Trap sources on
`999+1`: residue layouts → `phase`; pure digit layouts → `host`.

### Takeaways for the sizing rule

- **L** is the top of the contiguous passing range from 1 (int8: **379**),
  with the safety factor applied inside that range. **432** is the largest
  observed pass, not a sizing threshold; isolated passes above the first
  failure are unused. fp32/fp16 **1024** is the sweep cap, not a measured
  limit.
- Compiler alphabets 7, 10, 11, 13, 17 all pass the one-pair trial at every
  precision tested here.
- Checked residues: at k = 512 one crossing was a direct CRT out-of-range
  trap and 511 were check-disagreement fallbacks. Check disagreement is not
  a substitute for the exact bounds check; checked residues stay the default
  to test alongside that check.
- Pure digit layouts need a host-side range check for trap; digit+order can
  phase-trap at fp32.

## Open questions

- Whether coprime residues hold up as the default for internal values,
  against conditioned digit phases at the same wire budget.
- The measured L for each precision (from the first slice), and the
  safety factor applied to it.
- Whether the suggested per-class bases (16 internal, 10 for arithmetic)
  hold up, or a single base is simpler in practice.
- Which value classes get the order component, and its resolution.
- Whether pointers should use phases at all in learned modes, or stay
  exact scalars inside a snapped core with phases only at the learned
  interface.
- How decoding interacts with the smoothed `index_read` (A3): reading a
  table at a phase-coded address needs a decode first, or a phase-aware
  read.
- Cost of C on state size and step time, and where it pays off.
