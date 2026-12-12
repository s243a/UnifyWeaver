# Proposal: Declaring number representations in trained-model specs

**Status:** proposal only. Nothing here is implemented. The Prolog in §2–4
was run in SWI-Prolog over the full example grids (see "Check of the
examples"). The PyTorch mapping is an illustration, not an implementation.

**Builds on:**
- `docs/proposals/WAM_CIRCUIT_NUMBERS_PROPOSAL.md`: coprime residue phases
  and digit phases, the `number_encoding/1` option, the detection rule for
  check moduli, the sizing rule and its measured L, and the soft-snap
  cleanup in `prototypes/wam_circuit_numbers/mlp_cleanup.py`;
- `docs/proposals/DECLARATIVE_TRAINED_MODELS_PROPOSAL.md` (#4451): student,
  teacher and objective as declared Prolog, `param/2`, explicit loading
  modes, and parity of every compiled number against SWI.

**Question:** when a trained model reads or predicts a number, how does
the Prolog spec say how that number is represented, so that the encode
and decode layers are generated from the spec and checked against SWI,
like the rest of the model?

## 1. The gap

The trained-model spec (#4451) has scalar parameters and frozen expert
scores. The numbers proposal has phase codes, but only as an option of the
WAM circuit compiler. Neither lets a model spec say:

- "this input is a tree distance in 0–999, fed to the student as residue
  phases", or
- "the student predicts a depth, carried as base-10 digit phases; the
  teacher gives the exact integer".

Without a declaration, the encode layer is hand-written Python, and
nothing checks that it agrees with the Prolog values it stands for.

**The proposal:** a number representation is declared **per value class**,
with the existing `number_encoding/1` options and `grid(Lo, Hi)`. From the
declaration, UnifyWeaver generates three things:
- a fixed **encode** layer;
- an exact **decode**, and optionally a learned **cleanup** that starts
  from it;
- a **parity check**: decode(encode(x)) = x over the whole grid, in SWI and
  in the generated code.

## 2. Declarations

```prolog
% number_class(Class, grid(Lo, Hi)): a named class of integer values and
% its declared range. Every value of the class must lie in the grid.
number_class(dist,  grid(0, 999)).     % tree distance (count-to-dot, #4449)
number_class(depth, grid(0, 999)).     % folder depth

% number_repr(Class, Repr): Repr is scalar, or phase(Options) with the
% options of number_encoding/1 (WAM_CIRCUIT_NUMBERS_PROPOSAL.md, "Layout
% settings and defaults").
number_repr(dist,  phase([layout(residue), moduli([7, 11, 13]),
                          check_moduli([17]), overflow(trap)])).
number_repr(depth, phase([layout(digit), base(10),
                          cleanup(conditioned), overflow(trap)])).
```

- **The options are the numbers proposal's options**, not a second
  vocabulary: `layout`, `moduli`, `check_moduli`, `base`, `cleanup`,
  `components_per_digit`, `order_hint`, `overflow`. One resolver serves
  both the WAM circuit and model specs (open question 7).
- **No inferred default.** A class with no `number_repr/2` fact is an
  error, not silently `scalar`, the same rule as the explicit loading
  modes in #4451 §4. The numbers proposal's per-class defaults are for WAM
  value classes; a model's classes are the user's own.
- **Where a class is used:** a frozen feature or a student output names
  its class (§5). A value outside its grid is rejected when the data is
  encoded (`overflow(trap)`); it is never clipped.

**Note on check moduli.** The numbers proposal writes `check_moduli(N)` as
a count, sized automatically. The example lists the check modulus
explicitly, `check_moduli([17])`, so the resolved layout is visible.
Either form resolves to the same concrete layout.

### Resolution to a concrete layout

`moduli(auto)` and the digit count are resolved **once, at compile time**,
by the numbers proposal's sizing rule (moduli or base ≤ L for the target
precision). The result is a concrete layout term, recorded with the run so
the generated code and the Prolog reference can't disagree about it:

- `residue(Moduli, CheckModuli)`;
- `digit(Base, Digits)`, with periods `Base`, `Base²`, …, `Base^Digits`.

```prolog
% resolved_layout(Class, Layout): the concrete layout for Class, after
% checking that it covers the grid.
resolved_layout(Class, Layout) :-
    number_class(Class, grid(Lo, Hi)),
    number_repr(Class, phase(Opts)),
    memberchk(layout(Kind), Opts),
    resolve(Kind, Opts, Lo, Hi, Layout).

resolve(residue, Opts, Lo, Hi, residue(Ms, Cs)) :-
    memberchk(moduli(Ms), Opts),
    memberchk(check_moduli(Cs), Opts),
    append(Ms, Cs, All),
    Span is Hi - Lo + 1,
    prod(Ms, PM),
    (   PM >= Span -> true ; domain_error(moduli_cover(Span), Ms) ),
    (   pairwise_coprime(All) -> true ; domain_error(pairwise_coprime, All) ),
    % Detection rule: dropping any one modulus still covers the grid, so
    % one wrong residue is always detected.
    (   Cs == []
    ->  true
    ;   forall(select(_, All, Rest), ( prod(Rest, PR), PR >= Span ))
    ->  true
    ;   domain_error(detects_one_bad_residue(Span), All)
    ).
resolve(digit, Opts, Lo, Hi, digit(B, D)) :-
    memberchk(base(B), Opts),
    Span is Hi - Lo + 1,
    digits_needed(B, Span, 1, D).

digits_needed(B, Span, D, D) :- B^D >= Span, !.
digits_needed(B, Span, D0, D) :- D1 is D0 + 1, digits_needed(B, Span, D1, D).

prod(Ms, P) :- foldl([M, A0, A]>>(A is A0 * M), Ms, 1, P).
pairwise_coprime(Ms) :-
    forall(( select(A, Ms, R), member(B, R) ), gcd(A, B) =:= 1).
```

## 3. Encoding: an exact, fixed, generated layer

Each component of period `P` carries the pair `(cos 2πv/P, sin 2πv/P)`,
with `v = x − Lo`:
- for `residue(Ms, Cs)`, the periods are the moduli, then the check
  moduli;
- for `digit(B, D)`, the periods are `B`, `B²`, …, `B^D`, the clock hands
  of the numbers proposal.

```prolog
% encode(Class, X, Pairs): Pairs holds one Cos-Sin pair per component.
% X outside the grid is an error (overflow(trap)).
encode(Class, X, Pairs) :-
    number_class(Class, grid(Lo, Hi)),
    resolved_layout(Class, L),
    must_be(integer, X),
    (   between(Lo, Hi, X) -> true
    ;   domain_error(in_grid(Class, Lo, Hi), X)
    ),
    V is X - Lo,
    periods(L, Ps),
    maplist(pair(V), Ps, Pairs).

periods(residue(Ms, Cs), Ps) :- append(Ms, Cs, Ps).
periods(digit(B, D), Ps) :-
    numlist(1, D, Ks),
    maplist([K, P]>>(P is B^K), Ks, Ps).

pair(V, P, C-S) :- A is 2 * pi * V / P, C is cos(A), S is sin(A).
```

- **The encode layer is never trained.** It is fixed, like a frozen expert
  in #4451, and generated from the declaration.
- **Generated as a table, not as calls to `cos`.** For an integer grid, the
  generated layer is a constant tensor `[Hi − Lo + 1, components, 2]`,
  written from the Prolog `encode/3` values and indexed by `x − Lo`. The
  table is then checked against SWI value by value; a Python
  `torch.cos(2π·x/P)` could differ from SWI in the last bits and would
  have nothing to check against. This is the numbers proposal's "encode a
  known integer: an `index_read` from a precomputed constant table".
- Inputs are integers, so no gradient flows into the encode layer. The
  gradient flows in the layers that read the phases.

## 4. Decoding: exact, or a learned cleanup that starts from it

### Exact decode

Snap each component, then reconstruct:
- **residue:** snap each pair to its residue, combine the primary
  residues by the Chinese Remainder Theorem, and require every check
  residue to agree. A disagreement is an error (`phase_check_failed`),
  never a guess: one check modulus detects one bad residue but can't say
  which one it is;
- **digit:** fine to coarse, conditioned on the lower digits. At period
  `B^k`, subtract the decoded lower digits' rotation, then snap to `B`
  bins.

```prolog
% decode_exact(Class, Pairs, X): the integer whose encoding Pairs is.
decode_exact(Class, Pairs, X) :-
    number_class(Class, grid(Lo, Hi)),
    resolved_layout(Class, L),
    decode_layout(L, Pairs, V),
    X is V + Lo,
    (   X =< Hi -> true
    ;   domain_error(decoded_in_grid(Class, Lo, Hi), X)
    ).

decode_layout(residue(Ms, Cs), Pairs, V) :-
    append(Ms, Cs, Ps),
    maplist(snap, Ps, Pairs, Rs),
    length(Ms, N), length(RM, N), append(RM, RC, Rs),
    foldl(crt_step, RM, Ms, 0-1, V-_),
    (   maplist([R, M]>>(R =:= V mod M), RC, Cs) -> true
    ;   throw(phase_check_failed(Rs))
    ).
decode_layout(digit(B, _), Pairs, V) :-
    digits(Pairs, B, 1, 0, V).

% snap(P, Pair, R): the nearest of the P residues to the pair's angle.
snap(P, C-S, R) :- A is atan2(S, C), R is round(A * P / (2 * pi)) mod P.

% crt_step: extend V0 (mod N0) by residue R (mod M). M is small, so a
% search over 0..M-1 is enough for a reference.
crt_step(R, M, V0-N0, V-N) :-
    M1 is M - 1,
    once(( between(0, M1, T), (V0 + N0 * T) mod M =:= R )),
    V is V0 + N0 * T,
    N is N0 * M.

% digits(Pairs, B, P0, Lower, V): Lower is the value of the digits below
% period P0 * B, already decoded.
digits([], _, _, V, V).
digits([C-S|Rest], B, P0, Lower, V) :-
    P is P0 * B,
    A is atan2(S, C) - 2 * pi * Lower / P,      % remove the lower digits
    D is round(A * B / (2 * pi)) mod B,
    Lower1 is Lower + D * P0,
    digits(Rest, B, P, Lower1, V).
```

The exact decode is **not differentiable** (snapping and CRT are discrete).
It is used for readout, evaluation and parity checks. It is not used
inside a student's forward pass in the first slice (open question 3).

### Learned cleanup

A cleanup maps noisy phases back toward valid codewords, phase to phase.
It is declared as a student component with ordinary `param/2` facts, and
starts as the exact decode's soft version, as in
`prototypes/wam_circuit_numbers/mlp_cleanup.py`:
- one hidden ReLU unit per level of each component, with weights
  `κ · (cos θⱼ, sin θⱼ)` and bias `−κ · cos(π/P)`, so that at large `κ` it
  is the hard nearest-level snap;
- independent per component for residues;
- conditioned for digits: slower hands are cleaned after removing the
  decoded lower digits' rotation, never snapped to `B` bins on their own.

```prolog
% The cleanup's initial weights are generated from the layout, not
% written by hand. Its parameters are signed, like any learned layer.
cleanup(depth, learned_cleanup(init(hand_snap(kappa(48.0))))).
```

- **Contract at initialisation:** for every `x` in the grid,
  `decode_exact(cleanup(encode(x))) = x`. This is a generated check, like
  the round trip below.
- **After training,** the cleanup's output still goes through the exact
  decode for any integer readout. The cleanup can make phases easier to
  snap; it never replaces the snap.

## 5. Teacher scalars, student phases

The teacher can stay entirely scalar: `tree_dist/3` gives an integer, as
in #4451 §3. When the student **predicts** a number, the teacher's integer
is encoded by the same fixed layer to make the target. Nothing on the
teacher side changes.

```prolog
% The student predicts the true folder's depth, carried as phases.
% student_number(Ps, Q, Class, Pairs): Pairs has the class's layout.
student_number(Ps, Q, depth, Pairs) :- ... .     % learned, from Ps

% The teacher gives the exact integer, training only.
teacher_number(Q, depth, D) :- true_folder(Q, G), folder_depth(G, D).

% Objective: per component, cross-entropy over that component's levels,
% with the encoded teacher value as the target.
objective(phase_ce(depth, kappa(16.0))).
```

**The per-component loss.** For a component of period `P`, the student's
pair `(c, s)` scores level `j` with
`κ · (c · cos 2πj/P + s · sin 2πj/P)`, the same affinity as the cleanup's
hidden units. The loss is the cross-entropy against the teacher's level,
`v mod P` for residues, summed over components:
- every level is a class, so there's no −∞ and no `0 · (−∞)` term (the
  #4451 §4 warning);
- **digit layout:** the target at period `B^k` is the digit `d_{k−1}`.
  The offset from the lower digits is taken from the **teacher's** digits
  during training (teacher forcing), so one wrong low digit doesn't
  corrupt the targets above it.

**Inputs work the same way, in reverse.** A frozen numeric feature, such
as the candidate folder's depth, is fed to the student as its encoded
phases instead of a scalar: `frozen_number(C, depth, D)`, encoded through
the class's table.

## 6. Parity checks per declaration

Each declaration generates these checks. They run on the declared grid
exhaustively, so grids are bounded in the first slice (open question 5).

1. **Resolution:** the resolved layout covers the grid. For residues with
   check moduli, dropping any one modulus still covers it (§2).
2. **Round trip, in SWI:** `decode_exact(encode(x)) = x` for every `x` in
   the grid.
3. **Generated table vs. SWI:** every entry of the generated encode table
   equals SWI's `encode/3` value, to float32 rounding.
4. **Round trip, generated:** the generated exact decode, applied to the
   float32 table, returns `x` for every `x`.
5. **Overflow:** `Lo − 1` and `Hi + 1` are rejected at encode time, under
   `overflow(trap)`. Under `wrap(M)`, they wrap to the declared modulus.
6. **Detection:** for residues with a check modulus, one corrupted residue
   makes decoding fail with `phase_check_failed`, never return another
   value.
7. **Cleanup at initialisation** (when declared): the generated cleanup
   applied to every table row decodes to `x`.

These are the checks #4451 already asks of every compiled number,
specialised to number representations. They don't depend on training.

## 7. Mapping to PyTorch

| Prolog | PyTorch |
|---|---|
| `number_class(C, grid(Lo, Hi))` with `number_repr(C, phase(…))` | a constant buffer `[Hi − Lo + 1, K, 2]`, written from SWI's `encode/3`, indexed by `x − Lo` |
| `resolved_layout(C, L)` | generated constants: the periods, and for residues which ones are check moduli; recorded with the run |
| a frozen numeric feature of class `C` | a gather from that buffer: `[B, Kcand]` integers become `[B, Kcand, K, 2]` phases |
| `cleanup(C, learned_cleanup(init(hand_snap(κ))))` | an `nn.Module` per component, initialised from the levels as in `mlp_cleanup.py` |
| `objective(phase_ce(C, kappa(κ)))` | per component, `F.cross_entropy(κ · pairs @ levelsᵀ, target_levels)`, summed over components |
| `decode_exact/3` | a generated, non-differentiable function used for readout and parity, never inside `forward()` |

## 8. First demo (proposed, not started)

The smallest demo that proves the representation part, after the #4452
demo has landed, and reusing its generator rather than adding another:

1. Declare the two classes of §2 (`dist`: residues 7, 11, 13 + 17;
   `depth`: base-10 digits), both on `grid(0, 999)`.
2. Generate the encode tables and the exact decode, and run all the §6
   checks against SWI.
3. Add one frozen numeric feature to the #4452 student as phases, for
   example the candidate folder's depth, and recheck that every student
   logit still matches SWI.

No learned cleanup, no `phase_ce` objective and no training in the first
slice. They come after this parity demo, once dot has picked the first
value class (open question 1).

## Check of the examples

The §2–4 clauses were run in SWI-Prolog 9 on both example classes:
- `dist` resolves to `residue([7, 11, 13], [17])`, and `depth` to
  `digit(10, 3)`;
- the round trip `decode_exact(encode(x)) = x` holds for every `x` in
  0–999, for both classes;
- 1000 and −1 are rejected at encode time;
- the period-100 angle of `depth` at 47 is 169.2°, the numbers proposal's
  worked example;
- rotating the period-7 pair of `dist` at 500 by one level makes decoding
  fail with `phase_check_failed([4, 5, 6, 7])`;
- every pair of distinct values in 0–999 differs in at least two of the
  four residues (exhaustive);
- a residue declaration with moduli 9, 10, 11 is rejected, because
  990 < 1,000.

A separate NumPy check stored both encode tables as float32 and decoded
them with the same algorithms: both round trips hold for every `x` in
0–999. With each component scored against its levels by the §5 affinity,
the best level at every exact encoding is the true residue.

This only shows that the clauses behave as described. The check code isn't
part of this proposal.

## 9. Open questions for dot

1. **Which value classes first, in a trained model?** Candidates:
   - tree distance or depth from count-to-dot (#4449): small integer
     grids, available as teacher values today;
   - counts, such as the number of items in a folder: unbounded in
     principle, so they need a declared grid and an overflow policy;
   - candidate or folder IDs: equality only, residues or embeddings;
   - numbers in text, for the encoder proposal: base-10 digits.

   Which one would the bookmark model use first, as an input or as a
   prediction?
2. **Is per-class declaration the right granularity?** Or should a
   representation be attached to a predicate argument, such as
   `number_arg(tree_dist/3, 3, dist)`, so that it follows the data?
3. **Exact decode inside a student:** reject it in the first slice, as
   proposed, or allow a straight-through estimator?
4. **The phase loss:** per-component cross-entropy over levels (§5), or
   the cosine form `Σ (1 − cos(θ_student − θ_teacher))`? The
   cross-entropy has a level for every value; the cosine is smoother but
   has no notion of a wrong level.
5. **Grid size:** the checks are exhaustive. What bound is acceptable for
   the first slice, and how should larger grids be checked: sampling plus
   the boundaries, or structural arguments such as the detection rule?
6. **Negative and shifted grids:** encoding uses `x − Lo`. That's exact
   for encode and decode, but adding two encoded values counts `Lo`
   twice. Should arithmetic on phases be out of scope for model specs?
7. **One resolver for both uses:** should `number_encoding/1` for the WAM
   circuit and `number_repr/2` for model specs share one resolver module,
   so that sizing, L and the detection rule live in one place?
8. **Precision:** the resolver needs L for the training precision. Use
   the numbers proposal's measured values (int8: 379, contiguous from 1),
   or measure for each backend and dtype?

## Out of scope

- Any implementation: a resolver, generated layers, the cleanup, or the
  loss.
- Changes to the WAM circuit's phase mode or to the #4452 demo.
- Arithmetic on encoded values (addition, comparison) inside a model.
- Non-integer values.
