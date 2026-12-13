# Proposal: Declaring number representations in trained-model specs

**Status:** proposal only. Nothing here is implemented. The Prolog in §2–4
was run in SWI-Prolog over the whole example grid (see "Check of the
example"). The PyTorch mapping is an illustration, not an implementation.

**Builds on:**
- `docs/proposals/WAM_CIRCUIT_NUMBERS_PROPOSAL.md`: coprime residue phases
  and digit phases, the `number_encoding/1` options, the detection rule
  for check moduli, the sizing rule, and the soft-snap cleanup in
  `prototypes/wam_circuit_numbers/mlp_cleanup.py`;
- `docs/proposals/DECLARATIVE_TRAINED_MODELS_PROPOSAL.md` (#4451): student,
  teacher and objective as declared Prolog, explicit loading modes, and
  parity of every compiled number against SWI;
- count-to-dot (#4449): the exact tree-distance kernel
  (`src/unifyweaver/targets/wam_circuit_ancestry.pl`).

**Question:** when a trained model reads or predicts a number, how does
the Prolog spec say how that number is represented, so that the encode and
decode layers are generated from the spec and checked against SWI, like
the rest of the model?

## 1. The gap and the first value class

The trained-model spec (#4451) has scalar parameters and frozen expert
scores. The numbers proposal has phase codes, but only as an option of the
WAM circuit compiler. Neither lets a model spec say "this number is
carried as residue phases", and without that the encode layer is
hand-written Python that nothing checks against Prolog.

**The first value class is tree distance, as a teacher value.**
- The exact kernel from count-to-dot (#4449) gives an independent answer
  to compare every encoded and decoded value against.
- **Distance to the true home folder stays on the teacher side.** The
  student never receives it as an input: at inference it doesn't know the
  home. A student may later *predict* a distance (§9), with the teacher's
  exact distance as the target.

**What the first slice proves:** the generated representation preserves
the exact tree distance on the declared grid, and refuses the errors it
claims to detect. It says nothing yet about how well a learned model
predicts phases.

## 2. Declared options and the resolved layout

Two things are kept apart:
- the **declared options**, in the numbers proposal's own vocabulary;
- the **resolved layout**, the concrete moduli the code is generated for.

In the numbers proposal, `check_moduli(N)` is a **count**, and a compiler
with automatic sizing would choose which moduli to use. `check_moduli(1)`
doesn't imply `[17]`: on this grid, `[16]` meets the same rules (§2
check). The first slice has no automatic sizing, so **the resolved layout
is pinned explicitly**, and the resolver only checks it against the
declared options.

```prolog
% number_class(Class, grid(Lo, Hi)): a named class of integers and its
% declared range. Every value of the class must lie in the grid.
number_class(dist, grid(0, 999)).          % tree distance (#4449)

% number_repr(Class, Repr): Repr is scalar, or phase(Options) with the
% options of number_encoding/1. check_moduli(N) is a count.
number_repr(dist, phase([layout(residue), moduli([7, 11, 13]),
                         check_moduli(1), overflow(trap)])).

% pinned_layout(Class, Layout): the concrete layout for this demo. Not
% chosen by the compiler; checked against the declared options.
pinned_layout(dist, residue([7, 11, 13], [17])).

% decode_policy(Class, Policy): what the decoder refuses (§4).
decode_policy(dist, [snap_margin(0.125), min_radius(0.5)]).
```

- **No inferred defaults.** A class with no `number_repr/2`, no pinned
  layout or no decode policy is an error, not silently `scalar`. This is
  the same rule as the explicit loading modes in #4451 §4.
- A value outside its grid is rejected when it is encoded
  (`overflow(trap)`). It is never clipped.

```prolog
% resolved_layout(Class, Layout): the pinned layout, after checking it
% against the declared options and the grid.
resolved_layout(Class, residue(Ms, Cs)) :-
    number_class(Class, grid(Lo, Hi)),
    number_repr(Class, phase(Opts)),
    pinned_layout(Class, residue(Ms, Cs)),
    (   memberchk(layout(residue), Opts) -> true
    ;   domain_error(layout(residue), Opts)
    ),
    (   memberchk(moduli(Ms0), Opts), Ms0 \== auto, Ms0 \== Ms
    ->  domain_error(declared_moduli(Ms0), Ms)
    ;   true
    ),
    memberchk(check_moduli(NC), Opts),
    (   length(Cs, NC) -> true ; domain_error(check_moduli_count(NC), Cs) ),
    append(Ms, Cs, All),
    Span is Hi - Lo + 1,
    prod(Ms, PM),
    (   PM >= Span -> true ; domain_error(moduli_cover(Span), Ms) ),
    (   pairwise_coprime(All) -> true ; domain_error(pairwise_coprime, All) ),
    % Detection rule: dropping any one modulus still covers the grid.
    (   forall(select(_, All, Rest), ( prod(Rest, PR), PR >= Span ))
    ->  true
    ;   domain_error(detects_one_bad_residue(Span), All)
    ).

prod(Ms, P) :- foldl([M, A0, A]>>(A is A0 * M), Ms, 1, P).
pairwise_coprime(Ms) :-
    forall(( select(A, Ms, R), member(B, R) ), gcd(A, B) =:= 1).
```

## 3. Encoding: an exact, fixed, generated layer

Each component of period `P` carries the pair `(cos 2πv/P, sin 2πv/P)`,
with `v = x − Lo`. The periods are the moduli, then the check moduli.

```prolog
% encode(Class, X, Pairs): one Cos-Sin pair per component, moduli first,
% then check moduli. X outside the grid is an error (overflow(trap)).
encode(Class, X, Pairs) :-
    number_class(Class, grid(Lo, Hi)),
    resolved_layout(Class, residue(Ms, Cs)),
    must_be(integer, X),
    (   between(Lo, Hi, X) -> true
    ;   domain_error(in_grid(Class, Lo, Hi), X)
    ),
    V is X - Lo,
    append(Ms, Cs, Ps),
    maplist(pair(V), Ps, Pairs).

pair(V, P, C-S) :- A is 2 * pi * V / P, C is cos(A), S is sin(A).
```

- **The encode layer is never trained.** It is fixed, like a frozen expert
  in #4451, and generated from the declaration.
- **Generated as a table, not as calls to `cos`.** For an integer grid,
  the layer is a constant tensor `[Hi − Lo + 1, components, 2]`, written
  from SWI's `encode/3` values and indexed by `x − Lo`. Each entry is then
  checked against SWI. A Python `torch.cos(2π·x/P)` could differ from SWI
  in the last bits and would have nothing to check against. This is the
  numbers proposal's "encode a known integer: an `index_read` from a
  precomputed constant table".

## 4. Decoding: what it returns, and what it refuses

`decode/3` returns `value(X)` or `refused(Reason)`. It never throws on a
bad code, and it never guesses.

**It refuses:**
- **the wrong number of pairs:** exactly one pair per declared component
  (here 4), so an empty list, or a list that's too short or too long, is
  `refused(pair_count(4))`;
- **a non-finite component:** NaN or infinity, `refused(not_finite(P))`;
- **a pair near the origin:** radius below `min_radius`,
  `refused(small_radius(P))`. Its angle carries no information;
- **a pair near a half-bin:** the angle, in units of `2π/P`, lies within
  `snap_margin` of the midpoint between two levels,
  `refused(near_half_bin(P))`. An exact tie is always refused, never
  rounded either way;
- **check-residue disagreement:** after Chinese remaindering of the
  primary residues, every check residue must agree,
  `refused(check_mismatch(Residues))`;
- **out of grid:** a reconstructed value above `Hi`,
  `refused(out_of_grid(X))`.

```prolog
% decode(Class, Pairs, Result): Result is value(X) or refused(Reason).
decode(Class, Pairs, Result) :-
    number_class(Class, grid(Lo, Hi)),
    resolved_layout(Class, residue(Ms, Cs)),
    decode_policy(Class, Policy),
    append(Ms, Cs, Ps),
    length(Ps, N),
    (   \+ ( is_list(Pairs), length(Pairs, N) )
    ->  Result = refused(pair_count(N))
    ;   maplist(snap(Policy), Ps, Pairs, Snaps),
        (   member(refused(Why), Snaps)
        ->  Result = refused(Why)
        ;   maplist([level(R), R]>>true, Snaps, Rs),
            length(Ms, NM), length(RM, NM), append(RM, RC, Rs),
            foldl(crt_step, RM, Ms, 0-1, V-_),
            X is V + Lo,
            (   \+ maplist([R, M]>>(R =:= V mod M), RC, Cs)
            ->  Result = refused(check_mismatch(Rs))
            ;   X > Hi
            ->  Result = refused(out_of_grid(X))
            ;   Result = value(X)
            )
        )
    ).

% snap(Policy, P, Pair, Snap): Snap is level(R), the nearest of the P
% levels, or refused(Why).
snap(Policy, P, Pair, Snap) :-
    memberchk(snap_margin(Mg), Policy),
    memberchk(min_radius(R0), Policy),
    (   Pair = C-S, finite_number(C), finite_number(S)
    ->  Rad is sqrt(C * C + S * S),
        T is atan2(S, C) * P / (2 * pi),       % angle in units of levels
        L is round(T),
        (   Rad < R0               -> Snap = refused(small_radius(P))
        ;   abs(T - L) >= 0.5 - Mg -> Snap = refused(near_half_bin(P))
        ;   Lv is L mod P, Snap = level(Lv)
        )
    ;   Snap = refused(not_finite(P))
    ).

finite_number(X) :-
    number(X),
    \+ ( float(X), float_class(X, Cl), memberchk(Cl, [nan, infinite]) ).

% crt_step: extend V0 (mod N0) by residue R (mod M). M is small, so a
% search over 0..M-1 is enough for a reference.
crt_step(R, M, V0-N0, V-N) :-
    M1 is M - 1,
    once(( between(0, M1, T), (V0 + N0 * T) mod M =:= R )),
    V is V0 + N0 * T,
    N is N0 * M.
```

### What the check modulus guarantees

On this grid, with moduli 7, 11 and 13 and check modulus 17:
- **Any one wrong snapped residue is detected.** Changing one residue to
  any other level gives 44,000 substitutions (1,000 values × (6 + 10 + 12
  + 16) wrong levels). All of them are refused, by check mismatch. This
  follows from the detection rule: two in-range values differ in at least
  two residues.
- **Two wrong residues can turn one valid code into another.** 0 and 77
  agree mod 7 and mod 11 (both 0), and differ only mod 13 and mod 17. So
  changing the mod-13 and mod-17 residues of 0 to 77's gives a valid
  code, and it decodes to `value(77)`. The check modulus detects one
  error; it neither detects every pair of errors nor corrects anything.
- **Detection is not correction.** A refusal doesn't say which residue
  was wrong.

### On refusal

The decoder never substitutes a guess. What happens next depends on
whether the exact answer is available:
- **The endpoints are known** (the candidate `C` and, on the teacher side,
  the true home `G`): use the exact kernel, `tree_dist(C, G, D)`.
- **The endpoints aren't known** (for example, a student's predicted
  phases at inference): report the value as unknown, and let the caller
  treat it as uncertainty.

```prolog
% teacher_dist_from_code(C, G, Pairs, D): the teacher's distance, decoded
% from its code, or from the exact kernel when the code is refused.
teacher_dist_from_code(C, G, Pairs, D) :-
    decode(dist, Pairs, R),
    (   R = value(D) -> true
    ;   tree_dist(C, G, D)                % exact (#4449)
    ).
```

## 5. Parity checks for the first slice

All of these are exhaustive on the declared grid, and none depends on
training.

1. **Resolution:** the pinned layout matches the declared options (layout,
   moduli, the count of check moduli), covers the grid, is pairwise
   coprime, and meets the detection rule.
2. **Round trip, SWI:** `decode(encode(x)) = value(x)` for every `x` in
   0–999.
3. **Generated table vs. SWI:** every entry of the generated encode table
   equals SWI's `encode/3` value, to float32 rounding.
4. **Round trip, generated:** the generated decoder, applied to the
   float32 table, returns `value(x)` for every `x`.
5. **Single substitutions:** all 44,000 single-residue substitutions are
   refused, in SWI and in the generated decoder.
6. **The two-error counterexample:** 0 with its mod-13 and mod-17
   residues replaced by 77's decodes to `value(77)`, in both. The test
   pins down the documented limit.
7. **Refusals:** an empty list, 3 pairs, 5 pairs, a NaN component, a zero
   pair, and an exact half-bin tie are each refused, with the stated
   reason, in both.
8. **Overflow:** −1 and 1000 are rejected at encode time.
9. **Tree distance:** on the #4452 demo forest, every `(candidate, home)`
   distance from the exact kernel lies in the grid and round-trips.
   `teacher_dist_from_code/4` agrees with the kernel on every pair,
   including pairs whose code was deliberately corrupted.

## 6. Mapping to PyTorch

| Prolog | PyTorch |
|---|---|
| `number_class/2`, `pinned_layout/2` | a constant buffer `[1000, 4, 2]` written from SWI's `encode/3`, indexed by `x − Lo`; the periods and which of them are check moduli, as generated constants |
| `decode/3` | a generated, non-differentiable function that returns a value or a refusal reason; used for readout and parity, never inside `forward()` |
| `decode_policy/2` | generated constants: `snap_margin`, `min_radius` |
| `teacher_dist_from_code/4` | teacher-side data preparation, before training, never inside `forward()` |

## 7. First demo (proposed, not started)

One explicit layout and no learning. After the #4452 demo has landed,
reusing its forest generator:

1. Declare `dist` as in §2: residues 7, 11 and 13, check modulus 17, grid
   0–999, `overflow(trap)`, with the layout pinned.
2. Generate the encode table and the decoder.
3. Run every §5 check against SWI.

No digit phases, automatic sizing, learned cleanup, phase loss or
training. Those come after this result (§9).

## 8. Precision

The demo pins its moduli, so it doesn't depend on the sizing rule's L.
The numbers proposal's measured L (for example int8: 379) came from that
benchmark's NumPy rotate-and-cleanup sweep. **It isn't a guarantee for
another backend, dtype or operation.** Before automatic sizing is used
with a training backend, L has to be measured for that backend and dtype
(open question 6).

## 9. Later, after the first slice

Not part of the first demo; recorded so the first slice doesn't paint
them into a corner:
- **Digit phases** (base 10 for numbers read out as text), with the
  conditioned, fine-to-coarse decoder. The decoder must also require
  exactly one pair per declared digit, with the same refusals as §4.
- **Automatic sizing:** `moduli(auto)`, and check moduli chosen by count,
  using L measured for the backend.
- **Learned cleanup:** a soft-snap network initialised from the exact
  snap, as in `mlp_cleanup.py`, declared with ordinary `param/2` facts.
  Its output still goes through `decode/3` for any integer readout.
- **A student that predicts a number:** for example, a distance, with the
  teacher's exact distance encoded as the target. A per-component
  cross-entropy over levels is one candidate loss: level `j` of period `P`
  scores `κ · (c cos 2πj/P + s sin 2πj/P)`, the same affinity as the
  cleanup's hidden units.
- **Frozen numeric inputs as phases,** for values the student may see at
  inference, such as the candidate folder's own depth. Never the distance
  to the true home.

## Check of the example

The §2–4 clauses were run in SWI-Prolog 9:
- the pinned layout resolves, and `decode(encode(x)) = value(x)` holds for
  every `x` in 0–999;
- all 44,000 single-residue substitutions are refused, all by check
  mismatch;
- 0 with its mod-13 and mod-17 residues replaced by 77's decodes to
  `value(77)`;
- an empty list, 3 pairs and 5 pairs give `refused(pair_count(4))`; a NaN
  component gives `refused(not_finite(7))`; a zero pair gives
  `refused(small_radius(7))`; an exact half-bin tie on the mod-7 pair
  gives `refused(near_half_bin(7))`;
- −1 and 1000 are rejected at encode time;
- with `check_moduli(1)` declared, the pinned check moduli `[17, 19]` are
  rejected (two, not one), `[2]` is rejected by the detection rule, and
  `[16]` is accepted. So the count alone doesn't select 17.

A separate NumPy check stored the encode table as float32 and decoded it
with the same algorithm: the round trip holds for every `x` in 0–999.

This only shows that the clauses behave as described. The check code isn't
part of this proposal.

## Open questions for review

1. **`snap_margin` and `min_radius`:** the demo pins 0.125 of a level and
   0.5. They only matter once codes are noisy. Should they be fixed per
   class, or tuned on validation data, as #4451's open question 5 asks of
   other fitted values?
2. **Unknown on refusal:** when the endpoints aren't known, what does
   "unknown" become downstream: a masked loss term, an abstention, or a
   fall back to a scalar path?
3. **Per-class or per-argument declarations:** should a representation
   attach to a value class, as here, or to a predicate argument, such as
   `number_arg(tree_dist/3, 3, dist)`?
4. **Exact decode inside a student:** reject it, as proposed, or allow a
   straight-through estimator later?
5. **Grid size:** the checks are exhaustive. What bound is acceptable, and
   how should larger grids be checked?
6. **Measuring L:** per backend and dtype, with the same contiguous-range
   rule as the numbers proposal, before automatic sizing is enabled?
7. **One resolver for both uses:** should the WAM circuit's
   `number_encoding/1` and model specs' `number_repr/2` share one
   resolver module?

## Out of scope

- Any implementation: the resolver, the generated layers, or the checks.
- Changes to the WAM circuit's phase mode or to the #4452 demo.
- Arithmetic on encoded values inside a model.
- Non-integer values.
