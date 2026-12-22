:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% rewrite_check.pl - rewrite check for generated Rattle contracts (slices R1, R2)
%
% Design: docs/proposals/RATTLE_REWRITE_PROOFS.md. This module rewrites the
% generated function with named theorems and compares the result with its
% `ensures`. A match is reported as
%     rewrite matched under checker rules; not Rattle-proved
% It trusts the theorems: until each is mirrored by an AnTT lemma that a
% Rattle build checks, a match is not a proof.
%
% R1 covers one shape, the generated accumulator fold, for test_sum and
% S2.1's steps:
%     let mut a: i64 = Init; for &x in xs { a <op>= x; } a
%     let mut a: i64 = Init; for _ in xs { a += 1; } a
% with op one of +, - and *, and two theorems, applied in order:
%   T1 loop to left fold. The loop becomes `foldl (λ a x. a op? x) Init xs`
%      in Either Panic: every i64 operation stays checked, so the panic path
%      and the order of iteration are kept (the binder for `_` is `_`). T1
%      says nothing about overflow.
%   T3 i64 to ℤ. Under a requires that is the resolved prefix-fits
%      definition for this fold (every running value, the seed included,
%      fits in i64), no checked step panics, and `op?` becomes `opℤ`
%      (+ℤ, -ℤ or *ℤ); an integer literal n becomes the ℤ literal `pos n`.
%      R1's step is one checked operation, so "every value the fold
%      evaluates" is the running value after each step. For *, that is
%      every running product (Rattle's i64 `*` panics only if the ℤ product
%      doesn't fit: core/src/ops/mul.rt, line 163, at the pinned commit).
% R2 (S2.3's right folds) covers the reversed loop:
%     let mut a: i64 = B; for &x in xs.iter().rev() { a = x op a; } a
%     let mut a: i64 = B; for _ in xs.iter().rev() { a += 1; } a
% with op one of +, - and *, the item on the left, and B an integer literal
% of 0 or more:
%   T2 reversed loop to right fold. The loop becomes
%      `foldr (λ x a. x op? a) B xs` (`foldr (λ _ a. a +? 1) B xs`) in
%      Either Panic, with the same side conditions as T1.
%   T3 as above, with the right prefix-fits definition: under a requires that
%      is that definition (every running value of the right fold, the base
%      included, fits in i64), `op?` becomes `opℤ` and the base B becomes
%      `pos B`.
% The rewritten term must equal the `ensures` right-hand side after renaming
% bound variables. Anything else is "not shown", never "not equivalent": a
% failed match is a gap in the theorem library, not a bug in the code.
%
% Deciding whether a theorem applies
%   An extractor reads the parsed function (contract_search.pl's reader,
%   which refuses anything outside its fragment) and states facts, and
%   known_false(Fact) where the complete parse shows the opposite. Each side
%   condition is a goal read in three values, after PyroLogi's maybe/2 (no
%   PyroLogi code is used here):
%     just(true)   the fact is stated,
%     just(false)  known_false(Fact) is stated,
%     nothing      neither is stated (open world: no \+ on facts).
%   Both stated is a checker error, never a pass. A theorem applies when
%   every side condition is just(true), doesn't apply when one is
%   just(false), and is unknown otherwise. Unknown never becomes a claim:
%   the contract falls back to the counter-example search.
%
% The theorems' own statements are also sampled (theorem_samples/4): on
% boundary and random inputs, T1's checked fold must give the same result or
% the same panic as running the code, and under the requires T3's ℤ fold must
% equal it. Sampling a theorem shows it on those inputs only.

:- module(rattle_rewrite_check, [
    rewrite_check/4,        % +RtText, +SpecsText, +Options, -Report
    rewrite_claim/2,        % +Report, -ClaimText
    theorem_samples/4       % +RtText, +SpecsText, +Options, -Report
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(option)).
:- use_module(library(random)).
:- use_module(contract_search, [rt_function/2, run_function/4, eval_contract/5,
                                antt_term/2, specs_defs/2, rt_imports/2,
                                specs_imports/2, specs_signatures/2]).

%% ============================================================
%% Entry point
%% ============================================================

%% rewrite_check(+RtText, +SpecsText, +Options, -Report)
%  Report is one of
%    rewrite(matched, Steps)
%    rewrite(not_shown(Why), Steps)  Why = does_not_apply(Theorem, Conds)
%                                    | unknown(Theorem, Conds)
%                                    | no_match(Rewritten, Ensures)
%    checker_error(conflict(Fact))
%    not_in_fragment(What)
%  Steps lists the rewrites made: t1(Term) or t2(Term), then t3(Term).
%  Options (test hooks for the extractor): drop_facts(Fs) removes facts the
%  extractor stated, extra_facts(Fs) adds facts; both default to [].
rewrite_check(RtText, SpecsText, Options, Report) :-
    catch(rewrite_check_(RtText, SpecsText, Options, Report0),
          Error, error_report(Error, Report0)),
    Report = Report0.

error_report(rattle_fragment(R), R) :- !.
error_report(rewrite_checker(E), checker_error(E)) :- !.
error_report(E, _) :- throw(E).

rewrite_check_(RtText, SpecsText, Options, Report) :-
    rt_function(RtText, Fn),
    specs_defs(SpecsText, Specs),
    extract(Fn, RtText, SpecsText, Specs, Facts0, Parts),
    option(drop_facts(Drop), Options, []),
    option(extra_facts(Extra), Options, []),
    subtract(Facts0, Drop, Facts1),
    append(Facts1, Extra, Facts),
    run_theorems(Facts, Parts, Report).

% The loop theorem is T1 for a left fold and T2 for a right fold (the loop
% over xs.iter().rev()); a function with neither shape is reported against T1.
run_theorems(Facts, Parts, Report) :-
    parts_dir(Parts, Dir),
    fold_theorem(Dir, TL),
    conditions(TL, Facts, R1),
    (   R1 \== ok
    ->  Report = rewrite(not_shown(R1), [])
    ;   \+ loop_rewrite(Parts, _)          % facts added by hand, no loop to rewrite
    ->  Report = checker_error(facts_without_shape(TL))
    ;   loop_rewrite(Parts, Term1),
        Step1 =.. [TL, Term1],
        conditions(t3, Facts, R3),
        (   R3 \== ok
        ->  Report = rewrite(not_shown(R3), [Step1])
        ;   t3_rewrite(Term1, Term3),
            Steps = [Step1, t3(Term3)],
            conditions(compare(Dir), Facts, RC),
            Parts = parts(_, _, _, _, _, _, Ensures),
            (   RC \== ok
            ->  Report = rewrite(not_shown(RC), Steps)
            ;   ensures_rhs(Ensures, Rhs), alpha_equal(Term3, Rhs)
            ->  Report = rewrite(matched, Steps)
            ;   Report = rewrite(not_shown(no_match(Term3, Ensures)), Steps)
            )
        )
    ).

parts_dir(parts(Dir, _, _, _, _, _, _), Dir) :- !.
parts_dir(none, left).

fold_theorem(left, t1).
fold_theorem(right, t2).

%% rewrite_claim(+Report, -Text): the words a report may use. Never
%  "proved" or "verified".
rewrite_claim(rewrite(matched, _), "rewrite matched under checker rules; not Rattle-proved") :- !.
rewrite_claim(rewrite(not_shown(_), _), "not shown by rewrite; the counter-example search still applies") :- !.
rewrite_claim(checker_error(_), "checker error; no claim") :- !.
rewrite_claim(_, "outside the checker's fragment; no claim").

%% ============================================================
%% Three-valued side conditions
%% ============================================================

side_conditions(t1, [loop_shape(left_fold)|Cs]) :- loop_conditions(Cs).
side_conditions(t2, [loop_shape(right_fold)|Cs]) :- loop_conditions(Cs).
side_conditions(t3, [requires_is_fits_fold, fits_resolved, operators_resolved,
                     def_signature_matches, fits_def_matches_step,
                     step_is_one_checked_op]).
side_conditions(compare(left), [ensures_is_result_equation, foldl_resolved, prelude_names_unshadowed]).
side_conditions(compare(right), [ensures_is_result_equation, foldr_resolved, prelude_names_unshadowed]).

loop_conditions([names_distinct(loop), assigns_only(loop, acc), no_exit(loop),
                 one_statement_step(loop), step_reads_allowed(loop),
                 step_arith_only(loop), init_pure(acc)]).

% compare(Dir) is reported as compare.
theorem_name(compare(_), compare) :- !.
theorem_name(T, T).

%% maybe(+Facts, +Goal, -Value): just(true), just(false) or nothing.
%  A goal stated both ways is a checker error.
maybe(Facts, Goal, Value) :-
    (   memberchk(Goal, Facts) -> T = true ; T = none ),
    (   memberchk(known_false(Goal), Facts) -> F = true ; F = none ),
    (   T == true, F == true -> throw(rewrite_checker(conflict(Goal)))
    ;   T == true -> Value = just(true)
    ;   F == true -> Value = just(false)
    ;   Value = nothing
    ).

%% conditions(+Theorem, +Facts, -Result): ok when every side condition is
%  just(true); does_not_apply(Theorem, Conds) when any is just(false) (those
%  listed); else unknown(Theorem, Conds) with the ones that are nothing.
conditions(Key, Facts, Result) :-
    side_conditions(Key, Conds),
    theorem_name(Key, Theorem),
    maplist(maybe(Facts), Conds, Values),
    pairs_keys_values(Pairs, Conds, Values),
    findall(C, member(C-just(false), Pairs), False),
    findall(C, member(C-nothing, Pairs), Unknown),
    (   False \== [] -> Result = does_not_apply(Theorem, False)
    ;   Unknown \== [] -> Result = unknown(Theorem, Unknown)
    ;   Result = ok
    ).

%% ============================================================
%% Extractor
%% ============================================================

% Facts name roles, not variables: `acc` is the accumulator the function
% returns, `loop` its loop. The reader (contract_search.pl) accepts no
% `return`, `break`, `continue`, call or `while`, and refuses the whole
% function otherwise, so a complete parse is positive evidence of their
% absence; that is the only reason no_exit(loop) and step_arith_only(loop)
% are stated.

%% extract(+Fn, +RtText, +SpecsText, +Specs, -Facts, -Parts)
%  Parts = parts(Dir, Acc, InitTerm, X, Xs, Step, EnsuresTerm), Dir left or
%  right, or none when neither loop shape is there.
extract(Fn, RtText, SpecsText, Specs, Facts, Parts) :-
    Fn = fn(_, Params, Req, Ens, Body),
    (   loop_parts(Body, Params, Dir, Acc, Init, X, Xs, LoopBody)
    ->  findall(P, member(param(P, _), Params), PNames),
        fact_if(distinct_names([Acc, X|PNames]), names_distinct(loop), F0),
        loop_facts(Dir, Params, Acc, Init, X, LoopBody, InitTerm, Step, F1a),
        F1 = [F0|F1a],
        t3_facts(Dir, Params, Specs, SpecsText, Req, Acc, Init, X, Xs, Step, F2),
        compare_facts(Dir, RtText, Specs, Params, Ens, EnsTerm, F3),
        dir_shape(Dir, Shape, Other),
        append([[loop_shape(Shape), known_false(loop_shape(Other))], F1, F2, F3], Facts),
        Parts = parts(Dir, Acc, InitTerm, X, Xs, Step, EnsTerm)
    ;   Facts = [known_false(loop_shape(left_fold)), known_false(loop_shape(right_fold))],
        Parts = none
    ).

dir_shape(left, left_fold, right_fold).
dir_shape(right, right_fold, left_fold).

% Body is exactly `let mut acc: i64 = Init; for &x in xs { ... } acc` (a left
% fold) or the same over `xs.iter().rev()` (a right fold), xs a slice
% parameter. Nothing else before the loop: a `let` there could shadow a
% parameter the contracts name (dot's review of 9c3d090).
loop_parts([let(Acc, mut, Init), Loop, tail(var(Acc))], Params, Dir, Acc, Init, X, Xs, LoopBody) :-
    (   Loop = for(X, Xs, LoopBody) -> Dir = left
    ;   Loop = rev_for(X, Xs, LoopBody) -> Dir = right
    ),
    memberchk(param(Xs, slice(i64)), Params).

loop_facts(Dir, Params, Acc, Init, X, LoopBody, InitTerm, Step, Facts) :-
    assigned_vars(LoopBody, Vs0), sort(Vs0, Vs),
    fact_if(Vs == [Acc], assigns_only(loop, acc), F1),
    F2 = no_exit(loop),
    (   LoopBody = [assign(Acc, Op, E)]
    ->  Step = step(Op, E), F3 = one_statement_step(loop)
    ;   Step = none, F3 = known_false(one_statement_step(loop))
    ),
    i64_params(Params, Ps),
    (   Step = step(_, E1)
    ->  expr_vars(E1, Rs),
        fact_if(subset(Rs, [Acc, X|Ps]), step_reads_allowed(loop), F4),
        fact_if(arith_expr(E1), step_arith_only(loop), F5)
    ;   F4 = known_false(step_reads_allowed(loop)),
        F5 = known_false(step_arith_only(loop))
    ),
    (   init_term(Dir, Init, Ps, InitTerm) -> F6 = init_pure(acc)
    ;   InitTerm = none, F6 = known_false(init_pure(acc))
    ),
    Facts = [F1, F2, F3, F4, F5, F6].

fact_if(Cond, Fact, Out) :- ( call(Cond) -> Out = Fact ; Out = known_false(Fact) ).

i64_params(Params, Ps) :- findall(P, member(param(P, i64), Params), Ps).

% The seed is an i64 parameter or an integer literal; nothing else in R1.
% A right fold's base is an integer literal of 0 or more (R2), written pos B
% in its contract.
% A literal must also be an i64 (dot's review of bd0ba3b): rustc refuses one
% outside it, so the rewrite must not claim a fold from it.
init_term(left, var(P), Ps, n(P)) :- memberchk(P, Ps).
init_term(left, int(I), _, num(I)) :- i64_literal(I).
init_term(right, int(I), _, num(I)) :- I >= 0, i64_literal(I).

i64_literal(I) :- integer(I), I >= -9223372036854775808, I =< 9223372036854775807.

% The seed as the requires and ensures write it: a parameter by its name, a
% literal I of 0 or more as the ℤ literal pos I (a bare I is a natural number).
z_init_term(_, var(P), Ps, n(P)) :- memberchk(P, Ps).
z_init_term(_, int(I), _, Z) :- z_literal(I, Z).

assigned_vars([], []).
assigned_vars([S|Ss], Vs) :-
    (   S = assign(N, _, _) -> V1 = [N]
    ;   S = for(_, _, B) -> assigned_vars(B, V1)
    ;   S = rev_for(_, _, B) -> assigned_vars(B, V1)
    ;   V1 = []
    ),
    assigned_vars(Ss, V2), append(V1, V2, Vs).

expr_vars(var(N), [N]).
expr_vars(int(_), []).
expr_vars(op(_, L, R), Vs) :- expr_vars(L, A), expr_vars(R, B), append(A, B, Vs).

arith_expr(var(_)).
arith_expr(int(I)) :- i64_literal(I).
arith_expr(op(Op, L, R)) :- memberchk(Op, [add, sub, mul]), arith_expr(L), arith_expr(R).

%% T3's facts. The requires must be `specs.N Seed xs.now`, with Seed the
%  loop's seed and xs its list, and N's resolved definition the prefix-fits
%  definition for this fold:
%      N t [] = Fits 64 t
%      N t (x ∷ r) = Fits 64 t × N (t opℤ x) r
%  with opℤ the step's operation, the accumulator on the left. Fits must be
%  the one imported from Rattle.core.specs.Numbers.Int (signed range), not
%  a local definition. The definition is matched, not its name.
%  For a right fold (R2), the right prefix-fits definition:
%      N b [] = Fits 64 b
%      N b (x ∷ r) = N b r × Fits 64 (x opℤ foldr (λ y t. y opℤ t) b r)
%  (for the Acc + 1 step, (_ ∷ r) and foldr (λ _ t. t +ℤ pos 1) b r +ℤ pos 1),
%  foldr being std.List's.
t3_facts(Dir, Params, Specs, SpecsText, Req, Acc, Init, X, Xs, Step, Facts) :-
    i64_params(Params, Ps),
    (   Req \== none,
        antt_term(Req, ReqT),
        ReqT = app(app(Head, SeedT), param(Xs)),
        spec_head(Head, Specs, DefName),
        z_init_term(Dir, Init, Ps, SeedT0), SeedT == SeedT0
    ->  F1 = requires_is_fits_fold, Def = DefName
    ;   F1 = known_false(requires_is_fits_fold), Def = none
    ),
    specs_imports(SpecsText, Imports),
    (   memberchk('Fits'-_, Specs) -> F2 = [known_false(fits_resolved)]
    ;   memberchk('import'(Mod, 'Fits'), Imports)
    ->  ( Mod == 'Rattle.core.specs.Numbers.Int' -> F2 = [fits_resolved] ; F2 = [known_false(fits_resolved)] )
    ;   F2 = []                                  % no evidence either way
    ),
    (   step_op(Dir, Step, Acc, X, Op, Operand) -> F4 = step_is_one_checked_op ; F4 = known_false(step_is_one_checked_op) ),
    imports_fact(Dir, Imports, Specs, Op, Operand, F2b),
    signature_fact(SpecsText, Def, F2c),
    (   Def == none -> F3 = []                   % nothing to match against
    ;   nonvar(Op), zop(Op, ZOp),
        memberchk(Def-Eqs, Specs), fits_def(Dir, Def, Eqs, ZOp, Operand)
    ->  F3 = [fits_def_matches_step]
    ;   F3 = [known_false(fits_def_matches_step)]
    ),
    append([[F1], F2, F2b, F2c, F3, [F4]], Facts).

% The other names the definition and the ℤ fold use, each with the module the
% generated specs import it from (dot's review of f7d80bc). R1 checks this
% import set; it is not a general name resolver. A name imported from another
% module, or defined locally, doesn't apply; a missing import is unknown. The
% step's operator is required (◌+ℤ◌, ◌-ℤ◌ or ◌*ℤ◌), and pos when the step
% adds a literal; with no step shape, only the common names.
%  A right fold's definition also names foldr, from std.List.
required_import(_, _, _, 'RattleIntegers.Integer', 'ℤ').
required_import(_, Op, _, 'RattleIntegers.Integer', Name) :- nonvar(Op), zop_import(Op, Name).
required_import(_, _, Operand, 'RattleIntegers.Integer', pos) :- nonvar(Operand), Operand = lit(_).
required_import(_, _, _, 'std.List', 'List').
required_import(_, _, _, 'std.List', '[]').
required_import(_, _, _, 'std.List', '◌∷◌').
required_import(right, _, _, 'std.List', foldr).

zop_import(add, '◌+ℤ◌').
zop_import(sub, '◌-ℤ◌').
zop_import(mul, '◌*ℤ◌').

imports_fact(Dir, Imports, Specs, Op, Operand, Facts) :-
    findall(V, ( required_import(Dir, Op, Operand, M, N), import_value(Imports, Specs, M, N, V) ), Vs),
    (   memberchk(false, Vs) -> Facts = [known_false(operators_resolved)]
    ;   memberchk(missing, Vs) -> Facts = []
    ;   Facts = [operators_resolved]
    ).

import_value(Imports, Specs, M, N, V) :-
    (   memberchk(N-_, Specs) -> V = false
    ;   memberchk('import'(M1, N), Imports) -> ( M1 == M -> V = true ; V = false )
    ;   V = missing
    ).

% `[pub] N : ℤ → List ℤ → Type 0` for the requires' definition.
signature_fact(_, none, []) :- !.
signature_fact(SpecsText, Def, Facts) :-
    specs_signatures(SpecsText, Sigs),
    (   memberchk(sig(Def, Ty), Sigs)
    ->  (   Ty == [name('ℤ'), rw('→'), name('List'), name('ℤ'), rw('→'), rw('Type'), num(0, true)]
        ->  Facts = [def_signature_matches]
        ;   Facts = [known_false(def_signature_matches)]
        )
    ;   Facts = []
    ).

spec_head(spec(N), Specs, N) :- memberchk(N-_, Specs).

% One checked operation, accumulator on the left, on its right the item
% (Operand = item) or an integer literal (Operand = lit(I), the Acc + 1 step;
% the loop variable is then `_`, so the step can't read the item).
step_op(left, step(Op, E), _, X, Op, Operand) :- memberchk(Op, [add, sub, mul]), step_operand(E, X, Operand).
step_op(left, step(set, op(Op, var(Acc), E)), Acc, X, Op, Operand) :- step_operand(E, X, Operand).
% A right fold's step has the item on the left (`a = x op a`), or is
% `a += 1` with the loop variable `_` (Operand = lit(1), the accumulator on
% the left, as its ℤ step `t +ℤ pos 1` has it).
step_op(right, step(set, op(Op, var(X), var(Acc))), Acc, X, Op, item_left) :-
    X \== '_', memberchk(Op, [add, sub, mul]).
step_op(right, step(add, int(I)), _, '_', add, lit(I)) :- i64_literal(I).

step_operand(var(X), X, item) :- X \== '_'.
step_operand(int(I), _, lit(I)) :- i64_literal(I).

% ℤ operations the AnTT fragment has.
zop(add, plus).
zop(sub, minus).
zop(mul, times).

%  N t [] = Fits 64 t;  N t (y ∷ r) = Fits 64 t × N (t opℤ y) r, with y the
%  item; for a literal step, N t (_ ∷ r) = Fits 64 t × N (t opℤ pos n) r.
%  A pattern binder may not be named like a name the bodies read from outside
%  the equation (Fits, pos, or N itself in an unqualified self-call): it would
%  hide that name, and the bodies would only look like the rule (dot's review
%  of f7d5e92).
prefix_fits_def(N, [eq([var(T1), nil], B1), eq([var(T2), cons(Y, R)], B2)], ZOp, Operand) :-
    distinct_names([T2, Y, R]),
    \+ ( member(B, [T1, T2, Y, R]), memberchk(B, ['Fits', pos, N]) ),
    \+ memberchk('_', [T1, T2, R]),
    B1 = app(app(n('Fits'), num(64)), n(T1)),
    B2 = bin(both, app(app(n('Fits'), num(64)), n(T2)),
                   app(app(Self, bin(ZOp, n(T2), OpT)), n(R))),
    (   Operand == item -> Y \== '_', OpT = n(Y)
    ;   Operand = lit(I), Y == '_', z_literal(I, OpT)
    ),
    ( Self = n(N) ; Self = spec(N) ), !.

fits_def(left, N, Eqs, ZOp, Operand) :- prefix_fits_def(N, Eqs, ZOp, Operand).
fits_def(right, N, Eqs, ZOp, Operand) :- right_fits_def(N, Eqs, ZOp, Operand).

%  N b [] = Fits 64 b;  N b (y ∷ r) = N b r × Fits 64 (y opℤ foldr L b r),
%  L equal to λ y' t. y' opℤ t after renaming; for the literal step,
%  N b (_ ∷ r) = N b r × Fits 64 (foldr L b r +ℤ pos n), L equal to
%  λ _ t. t +ℤ pos n. No pattern binder may hide Fits, pos, foldr or N.
right_fits_def(N, [eq([var(B1), nil], E1), eq([var(B2), cons(Y, R)], E2)], ZOp, Operand) :-
    distinct_names([B2, Y, R]),
    \+ ( member(B, [B1, B2, Y, R]), memberchk(B, ['Fits', pos, foldr, N]) ),
    \+ memberchk('_', [B1, B2, R]),
    E1 = app(app(n('Fits'), num(64)), n(B1)),
    E2 = bin(both, app(app(Self, n(B2)), n(R)), app(app(n('Fits'), num(64)), Value)),
    Fold = app(app(app(n(foldr), Lam), n(B2)), n(R)),
    (   Operand == item_left
    ->  Y \== '_', Value = bin(ZOp, n(Y), Fold),
        Want = lam(y, lam(t, bin(ZOp, n(y), n(t))))
    ;   Operand = lit(I), Y == '_', z_literal(I, Z),
        Value = bin(ZOp, Fold, Z),
        Want = lam('_', lam(t, bin(ZOp, n(t), Z)))
    ),
    alpha_equal(Lam, Want),
    ( Self = n(N) ; Self = spec(N) ), !.

% The ℤ literal for a natural number: pos n. A bare n is a natural number.
z_literal(I, app(n(pos), num(I))) :- integer(I), I >= 0.

distinct_names(Ns) :- sort(Ns, S), length(Ns, L), length(S, L).

%% Facts for the comparison: the ensures is `result ≡ Rhs`, foldl is
%  std.List's (the ghost import), not a local definition, and no parameter
%  hides a name the ℤ fold reads from the prelude or the import (a parameter
%  named pos would; Rattle's statements README, "The prelude").
compare_facts(Dir, RtText, Specs, Params, Ens, EnsTerm, Facts) :-
    (   Ens \== none, antt_term(Ens, EnsTerm), EnsTerm = bin(equiv, n(result), _)
    ->  F1 = ensures_is_result_equation
    ;   EnsTerm = none, F1 = known_false(ensures_is_result_equation)
    ),
    rt_imports(RtText, Ghosts),
    dir_fold(Dir, Fold, Resolved),
    (   memberchk(Fold-_, Specs) -> F2 = [known_false(Resolved)]
    ;   memberchk('import'('std.List', Fold), Ghosts) -> F2 = [Resolved]
    ;   F2 = []
    ),
    findall(P, member(param(P, _), Params), PNames),
    fact_if(\+ ( member(P, PNames), memberchk(P, [pos, foldl, foldr, result]) ), prelude_names_unshadowed, F3),
    Facts = [F1, F3|F2].

dir_fold(left, foldl, foldl_resolved).
dir_fold(right, foldr, foldr_resolved).

ensures_rhs(bin(equiv, n(result), Rhs), Rhs).

%% ============================================================
%% Rewrites
%% ============================================================

%% T1: `let mut a = s; for &x in xs { a op= e; } a` becomes
%  `foldl (λ a x. a op? e) s xs` in Either Panic. op? is checked i64.
%  T2: `let mut a = b; for &x in xs.iter().rev() { a = e; } a` becomes
%  `foldr (λ x a. e?) b xs` in Either Panic, the item bound first, as in
%  foldr's step.
loop_rewrite(parts(left, Acc, InitT, X, Xs, step(Op, E), _),
             in_either_panic(app(app(app(n(foldl), lam(Acc, lam(X, CE))), InitT), param(Xs)))) :-
    step_body(Op, Acc, E, CE).
loop_rewrite(parts(right, Acc, InitT, X, Xs, step(Op, E), _),
             in_either_panic(app(app(app(n(foldr), lam(X, lam(Acc, CE))), InitT), param(Xs)))) :-
    step_body(Op, Acc, E, CE).

step_body(set, _, E, CE) :- !, checked_expr(E, CE).
step_body(Op, Acc, E, checked(Op, n(Acc), CE)) :- checked_expr(E, CE).

checked_expr(var(N), n(N)).
checked_expr(int(I), num(I)).
checked_expr(op(Op, L, R), checked(Op, A, B)) :- checked_expr(L, A), checked_expr(R, B).

%% T3: under the matched requires no step panics; drop Either Panic and
%  turn each checked operation into its ℤ operation.
t3_rewrite(in_either_panic(T1), T3) :- to_z(T1, T3a), z_base(T3a, T3).

% A literal seed or base is written pos I in the contract.
z_base(app(app(app(n(F), L), num(I)), Xs), app(app(app(n(F), L), Z), Xs)) :-
    memberchk(F, [foldl, foldr]), z_literal(I, Z), !.
z_base(T, T).

to_z(checked(Op, L, R), bin(ZOp, A, B)) :- !, zop(Op, ZOp), to_z_operand(L, A), to_z_operand(R, B).
to_z(T, T) :- atomic(T), !.
to_z(T0, T) :- T0 =.. [F|As0], maplist(to_z, As0, As), T =.. [F|As].

% An operand of a ℤ operation: a literal becomes pos n.
to_z_operand(num(I), Z) :- !, ( z_literal(I, Z) -> true ; Z = num(I) ).
to_z_operand(T, Z) :- to_z(T, Z).

%% Equal after renaming bound variables (λ names become de Bruijn indices).
alpha_equal(A, B) :- debruijn(A, [], DA), debruijn(B, [], DB), DA == DB.

debruijn(lam(X, B), S, lam(DB)) :- !, debruijn(B, [X|S], DB).
debruijn(n(X), S, D) :- !, ( nth0(I, S, Y), Y == X -> D = bound(I) ; D = free(X) ).
debruijn(T, _, T) :- atomic(T), !.
debruijn(T0, S, T) :- T0 =.. [F|As0], maplist([A0,A]>>debruijn(A0, S, A), As0, As), T =.. [F|As].

%% ============================================================
%% Sampling the theorems' statements
%% ============================================================

%% theorem_samples(+RtText, +SpecsText, +Options, -Report)
%  For each boundary and random input: T1's (or T2's) checked fold must
%  return the same value, or panic the same way, as running the code; where
%  the requires holds, T3's ℤ fold must equal the code's result.
%  Report = samples(stats(Checked, RequiresHeld), Mismatches), with the first
%  mismatch of each kind as mismatch(Kind, Args, Detail), or the rewrite
%  report when the theorems don't apply.
%  Options: runs(N) (default 2000), seed(S) (default 1), max_len(L) (default
%  6), and mutate(M), a deliberately wrong theorem the sampling must catch:
%  t1_right_fold (T1 folding from the right), t2_left_fold (T2 folding from
%  the left) or t3_ignore_requires (T3 used on every input, not only where
%  the requires holds). A mismatch's kind is the theorem: t1, t2 or t3.
theorem_samples(RtText, SpecsText, Options, Report) :-
    catch(theorem_samples_(RtText, SpecsText, Options, Report0),
          Error, error_report(Error, Report0)),
    Report = Report0.

theorem_samples_(RtText, SpecsText, Options, Report) :-
    rt_function(RtText, Fn),
    specs_defs(SpecsText, Specs),
    extract(Fn, RtText, SpecsText, Specs, Facts, Parts),
    parts_dir(Parts, Dir), fold_theorem(Dir, TL),
    conditions(TL, Facts, R1), conditions(t3, Facts, R3),
    (   R1 == ok, R3 == ok
    ->  loop_rewrite(Parts, T1), t3_rewrite(T1, T3),
        option(mutate(Mutate), Options, none),
        option(runs(Runs), Options, 2000),
        option(seed(Seed), Options, 1),
        option(max_len(MaxLen), Options, 6),
        set_random(seed(Seed)),
        Fn = fn(_, Params, _, _, _),
        findall(Args, maplist(edge_value, Params, Args), Edge),
        findall(Args, ( between(1, Runs, _), maplist(random_value(MaxLen), Params, Args) ), Random),
        append(Edge, Random, Inputs),
        foldl(sample_one(Specs, Fn, TL, T1, T3, Mutate), Inputs, s(0, 0, []), s(N, H, Found0)),
        reverse(Found0, Found),
        first_mismatch_per_kind(Found, Firsts),
        Report = samples(stats(N, H), Firsts)
    ;   R1 \== ok -> Report = rewrite(not_shown(R1), [])
    ;   Report = rewrite(not_shown(R3), [])
    ).

sample_one(Specs, Fn, TL, T1, T3, Mutate, Args, s(N0, H0, F0), s(N, H, F)) :-
    N is N0 + 1,
    Fn = fn(_, Params, _, _, _),
    findall(P=A, ( nth1(I, Params, param(P, _)), nth1(I, Args, A) ), Env),
    run_function(Fn, Args, [], Code),
    (   memberchk(Mutate, [t1_right_fold, t2_left_fold]) -> Order = reversed ; Order = own ),
    eval_loop(T1, Env, Order, Fold),
    (   Fold == Code -> F1 = F0 ; F1 = [mismatch(TL, Args, code(Code, fold(Fold)))|F0] ),
    eval_contract(Specs, Fn, Args, requires, Req),
    (   Req == true -> H is H0 + 1 ; H = H0 ),
    (   ( Req == true ; Mutate == t3_ignore_requires )
    ->  eval_z(T3, Env, Z),
        (   Code == returned(Z) -> F = F1 ; F = [mismatch(t3, Args, code(Code, z(Z)))|F1] )
    ;   F = F1
    ).

first_mismatch_per_kind(Ms, Firsts) :-
    findall(K, member(mismatch(K, _, _), Ms), Ks0), sort(Ks0, Ks),
    findall(M, ( member(K, Ks), once(( member(M, Ms), M = mismatch(K, _, _) )) ), Firsts).

% The checked fold in Either Panic: returned(V) or panic(overflow(Op)), the
% outcomes run_function/4 gives for the code. foldl's step binds the
% accumulator first and walks the list from its first item; foldr's binds the
% item first and walks from its last. Order reversed walks the other way (the
% mutants).
eval_loop(in_either_panic(app(app(app(n(Fold), lam(P1, lam(P2, Body))), InitT), param(Xs))),
          Env, Order, Outcome) :-
    value(InitT, Env, Z0),
    memberchk(Xs=List0, Env),
    fold_walk(Fold, Order, List0, List),
    catch(( foldl([Item, Acc0, Acc]>>( fold_env(Fold, P1, P2, Acc0, Item, Env, E),
                                       checked_value(Body, E, Acc) ),
                  List, Z0, V),
            Outcome = returned(V) ),
          rewrite_panic(Why), Outcome = panic(Why)).

fold_walk(foldl, own, L, L).
fold_walk(foldl, reversed, L, R) :- reverse(L, R).
fold_walk(foldr, own, L, R) :- reverse(L, R).
fold_walk(foldr, reversed, L, L).

fold_env(foldl, A, X, Acc0, Item, Env, [A=Acc0, X=Item|Env]).
fold_env(foldr, X, A, Acc0, Item, Env, [A=Acc0, X=Item|Env]).

checked_value(checked(Op, L, R), Env, V) :- !,
    checked_value(L, Env, A), checked_value(R, Env, B),
    arith(Op, A, B, V),
    (   V >= -9223372036854775808, V =< 9223372036854775807 -> true
    ;   throw(rewrite_panic(overflow(Op)))
    ).
checked_value(T, Env, V) :- value(T, Env, V).

eval_z(app(app(app(n(Fold), lam(P1, lam(P2, Body))), InitT), param(Xs)), Env, V) :-
    z_value(InitT, Env, Z0),
    memberchk(Xs=List0, Env),
    fold_walk(Fold, own, List0, List),
    foldl([Item, Acc0, Acc]>>( fold_env(Fold, P1, P2, Acc0, Item, Env, E), z_value(Body, E, Acc) ),
          List, Z0, V).

z_value(bin(Op, L, R), Env, V) :- !, z_value(L, Env, A), z_value(R, Env, B), z_arith(Op, A, B, V).
z_value(app(n(pos), num(I)), _, I) :- !.
z_value(T, Env, V) :- value(T, Env, V).

z_arith(plus, A, B, V) :- V is A + B.
z_arith(minus, A, B, V) :- V is A - B.
z_arith(times, A, B, V) :- V is A * B.

value(num(I), _, I).
value(n(N), Env, V) :- memberchk(N=V, Env).

arith(add, A, B, V) :- V is A + B.
arith(sub, A, B, V) :- V is A - B.
arith(mul, A, B, V) :- V is A * B.

% Inputs, as in contract_search.pl: boundary values, then random ones.
edge_value(param(_, i64), V) :- member(V, [0, 1, -1, 9223372036854775807, -9223372036854775808]).
edge_value(param(_, slice(i64)), L) :-
    member(L, [[], [1], [-1], [1,-1], [-1,1], [9223372036854775807],
               [-9223372036854775808], [9223372036854775807, -9223372036854775808]]).

random_value(_, param(_, i64), V) :- random_i64(V).
random_value(MaxLen, param(_, slice(i64)), L) :-
    random_between(0, MaxLen, N), length(L, N), maplist(random_i64, L).

random_i64(V) :-
    random_between(1, 10, K),
    (   K =< 3 -> random_member(V, [0, 1, -1, 2, -2, 9223372036854775807, -9223372036854775808,
                                    9223372036854775806, -9223372036854775807,
                                    4611686018427387904, -4611686018427387904])
    ;   K =< 7 -> random_between(-100, 100, V)
    ;   random_between(-9223372036854775808, 9223372036854775807, V)
    ).
