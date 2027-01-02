# Rattle shared source-contract adapter (research only)

This slice adds one explicitly invoked descriptor reader. The shared
`sum_to/2` contract identifies a mathematical Nat model, not a Rattle
machine-integer program. On base `a42f6b8ee15b86eda696a2bfa838001839c797f5`
the Rattle linear-recursion hooks accept factorial and list folds, not this
numeric additive recurrence; the opt-in fold proof package requires
a three-argument ordered list-accumulator fold. Neither existing reviewed
proof can be attached to this two-argument source merely because it adds
integers. This adapter therefore does **not** emit code, attach a theorem,
promise a successful call, or alter compiler dispatch or trust policy.

## Explicit entry point

From repository root with an unbounded-integer SWI-Prolog 9.x host:

```prolog
?- use_module('src/unifyweaver/targets/rattle_source_contracts').
?- read_file_to_codes('tests/source_contracts/fixtures/sum_to.pl', S, [type(binary)]),
   read_file_to_codes('tests/source_contracts/fixtures/sum_to.contract', M, [type(binary)]),
   rattle_source_contract(sum_to_pilot, sum_to/2, S, M, [5, Slot], Descriptor).
```

The shared reader validates the exact source-byte SHA-256 and the logical
identity, mode, requested one-answer scope, two-clause recurrence and
typed formula. This bridge records that candidate, the **metadata-byte**
SHA-256, and independently requires the exact model and unproved status.
The input is a ground nonnegative integer and the output slot is a fresh
plain variable distinct from the descriptor. No output slot is bound.
No input code is consulted, evaluated or installed. Every call revalidates
the byte streams; passing a forged candidate record cannot bypass that.
Malformed, conflicting or unsupported byte streams remain refusals.

The returned record is ground inspectable data, **not** a proof token.
The example's mathematical output is 15, and proposed recursive
accumulated results range from 0 to 15. The record is explicitly
`research_only`, `source_proof(not_proved)`, `lowering_proof(not_proved)`,
`target_safety(not_checked)`, `native_verifier(not_run)`,
`admission(not_admitted)`. A future consumer must revalidate the inputs,
not trust a caller-supplied descriptor.

## Separate proposed arithmetic domain

The proposed implementation boundary would use signed i64 for a
nonnegative numeric recurrence with base 0, a positive guard, decrement
by one only under the guard and addition of the recursive result. It is
not a bound on the existing mathematical Nat contract.

With mathematical (unbounded) integers let T(n)=n(n+1)/2. Then
T(0)=0, T(k)=k+T(k-1) for positive k, and T(k) is nonnegative and
monotone. For 0 <= k <= n, the guarded decrement stays in [0,n],
and operands/results of the assumed recursive addition stay within
[0,T(n)]. Thus fitting the triangular result is a sufficient arithmetic
bound **for that particular hypothetical recurrence under its guard**.
It is not a machine-program proof. Computing the bound uses exact
unbounded host integers in constant many arithmetic operations, not a
loop over all n; it does not execute or measure the intended target.

| n | T(n) | n(n+1) |
|---:|---:|---:|
| 3,037,000,499 | 4,611,686,016,981,624,750 | 9,223,372,033,963,249,500 |
| 3,037,000,500 | 4,611,686,020,018,625,250 | 9,223,372,040,037,250,500 |
| 4,294,967,295 | 9,223,372,034,707,292,160 | 18,446,744,069,414,584,320 |
| 4,294,967,296 | 9,223,372,039,002,259,456 | 18,446,744,078,004,518,912 |

The signed-i64 maximum is 9,223,372,036,854,775,807.
The proposed recurrence bound is therefore 0..4,294,967,295. Larger
inputs are refused, including representable i64 inputs whose returned
sum would overflow. A **direct evaluation** of either side of the
mathematical postcondition (2*T(n) or n*(n+1)) in i64 would itself overflow
for n >= 3,037,000,500, even when every proposed recursive addition fits.
The descriptor separately marks that range as `exceeds`; it does not
compute either side in target i64. A future Rattle contract must keep the
formula in mathematical arithmetic or establish a separate representation
proof. A target using different operations may need a different bound.
No automatic conversion to a float or wrapping result is contemplated.

This range is not a runtime budget: billions of recursive calls could
exhaust stack, time or memory. Even within it, input representation,
lowering fidelity, every executed machine operation, effects, termination,
resource and ABI safety remain open. Existing unofficial/cached Rattle
toolchain provenance, untracked theorem subcommands, and authenticated
proof admission blockers are unaffected. No native theorem is produced
or claimed by this descriptor.

## Native SWI verification

```sh
swipl -q -f none -g run_tests -t halt tests/rattle_source_contract/test_rattle_source_contract.pl
swipl -q -f none -s tests/rattle_source_contract/test_isolation.pl
```

The tests compare exact ground descriptors, test the two distinct boundary
transitions, enumerate finite prefixes independently, exercise mode and
byte/hash/shape/formula refusals with non-execution markers, and compare
registered targets, the default Rattle hello emitter and the existing
ordered add-fold package before/after the opt-in. This is not native Rattle
verification; no native Rattle toolchain is required to use the descriptor.

## Second closed case: sum of squares (research only)

The same explicit entry point also accepts the shared canonical
`sum_squares_to_pilot`, `sum_squares_to/2` contract and the exact
source-byte SHA-256
`b5f7f23f1991a9ce068e22a4a95884558979e01a0a5a48d1c9a198f128df9349`.
The descriptor's closed profile is `sum_squares_to_i64_research_v1`;
it does not match the triangular model or accept a caller-provided proof.
The mathematical postcondition is 6*S(n) = n(n+1)(2n+1), with
S(0)=0 and S(k)=k*k+S(k-1) for k>0. The adapter refuses a different
source digest even if the shared validator accepts its AST and rebound
metadata hash. No i64 target execution is attempted.

| n | S(n) | n*n | 6*S(n) = n(n+1)(2n+1) |
|---:|---:|---:|---:|
| 1,664,510 | 1,537,228,269,774,331,135 | 2,770,593,540,100 | 9,223,369,618,645,986,810 |
| 1,664,511 | 1,537,231,040,371,200,256 | 2,770,596,869,121 | 9,223,386,242,227,201,536 |
| 3,024,616 | 9,223,371,388,520,336,796 | 9,148,301,947,456 | 55,340,228,331,122,020,776 |
| 3,024,617 | 9,223,380,536,828,333,485 | 9,148,307,996,689 | 55,340,283,220,970,000,910 |

With exact mathematical integers, nonnegative k, k*k and accumulated
S(k) are monotone within 0..n. A guarded k-1 lies in [0,n]; its square
and every recursive result/addition lie in [0,n*n] and [0,S(n)],
respectively. The proposed recurrence range is 0..3,024,616.
This bound is tight for the specified hypothetical recurrence: at
3,024,617 the sum exceeds MAX_I64. The raw formula range is stricter:
both 6*S(n) and n(n+1)(2n+1) fit signed i64 only through 1,664,510;
the individual nonnegative factors and partial product in the specified
parenthesization fit whenever their final product fits (at n=0,
all factors are themselves 0 or 1). This is not an assertion that
different machine evaluation orders, arithmetic operators, target ABI,
termination, resources or source-to-target lowering are verified.
The descriptor uses unbounded host arithmetic in constant many
arithmetic operations after the input bound; its status remains
research-only, not-proved, not-checked, native-verifier-not-run,
and not-admitted.

Run the second profile's separate focused suite:

```sh
swipl -q -f none -g run_tests -t halt tests/rattle_source_contract/test_rattle_square_contract.pl
```

The tests independently sum squares at every n from 0 to 256,
verify both boundary/+1 cases with exact integers and reject
cross-model metadata, rehashed noncanonical source, stale source,
forged source candidate, bad/aliased output and out-of-domain integer inputs.
The isolation script also calls the square descriptor before comparing
the registry, default emitter and reviewed fold outputs.
