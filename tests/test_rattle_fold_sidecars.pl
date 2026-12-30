:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% swipl -q -g run_sidecar_tests -t halt tests/test_rattle_fold_sidecars.pl
:- ensure_loaded(test_rattle_target).
:- use_module('../src/unifyweaver/targets/rattle_fold_sidecars').
:- use_module(library(sha), [sha_hash/3, hash_atom/2]).

reversed_plus([], A, A).
reversed_plus([H|T], A, S) :- B is H + A, reversed_plus(T, B, S).
reversed_minus([], A, A).
reversed_minus([H|T], A, S) :- B is H - A, reversed_minus(T, B, S).

reversed_times([], A, A).
reversed_times([H|T], A, S) :- B is H * A, reversed_times(T, B, S).

% A renamed composite predicate is not a reviewed native crate.
square_alias([], A, A).
square_alias([H|T], A, S) :- B is A + H * H, square_alias(T, B, S).

plain_pair(PI, C, S) :-
    target_registry:compile_to_target(rattle, PI, [rattle_form(plain)], C),
    rattle_specs(PI, S).

% Positive checks pin all proof and spec bytes to the reviewed prototype.
sidecar_hashes(test_sum,
    '883f4acdbdccbb54705e8a9f6cd5bca956d6f2283cd3016f00295f0c3910e0d0',
    '125e20f1558ff5a39939872b82a2f0076a2ca6d16cee996d1522c0a19e8a805a',
    '1879270b3fac860f6f236144b32aa0e313bb05567a77a100b4912cb86df6601c').
sidecar_hashes(sub_fold,
    '8e4367c76b1c512c98b345d900b8a9814f93bb91fb0f6d07320596c0ea63c959',
    '6684b10937e22ba86eced91802ed549a8ef68884a8042dd4f2c1187d56bea4ca',
    '008154f2dba5990747b30c4b6b9803e077bf50a85767b50db5380dc11d55dc48').
sidecar_hashes(mul_fold,
    '3b20d7880729b7d0b7296420b308cd0aee00d234c15c12136365d5160612d6e0',
    '5096890b072a2b9b354557cb5dbe0e1ad6f1aef912820dad694d74f1e342a0f0',
    '07851f56357d2ba3ff38a632cd08c536e760fe1bbe198e1487b20b46edf0af5d').

sidecar_hashes(sum_squares,
    'd3333a3650b1e5a145fd3d02c78b3d07a413c4ec9403bcaacdd335bf4abd06bd',
    '2b59258441fa7eead9495d805c3e620be660c7e62779078847c004b57481bf7b',
    '7b7de383dce6607ebe60dc7c6db910e78d9cfc30f1e996976297305a81b97f94').

sidecar_digest(Text, Hash) :-
    sha_hash(Text, Bytes, [algorithm(sha256), encoding(utf8)]),
    hash_atom(Bytes, Hash).

check_package(P) :-
    plain_pair(P/3, C, S),
    step_golden(P, C, S),
    findall(Fs, rattle_fold_package(P/3, C, S, Fs),
            [['BUILD.bazel'-_, 'src/lib.rt'-C, 'specs/Lib.antt'-Lib,
              'specs/Fold.antt'-Fold, 'proofs/Invariants.antt'-Inv, 'proofs/Lib.antt'-Proof]]),
    sidecar_hashes(P, L, I, B),
    sidecar_digest(Lib, L), sidecar_digest(Inv, I), sidecar_digest(Proof, B),
    sidecar_digest(Fold, 'd5f360630b5ea233f99b64dace65117a94b3269ee43ff77795bc52c31555eabe'),
    plain_pair(P/3, C, S).

% The ordinary emitter accepts all these. In particular reversed_plus
% generates the same normalized += as the admitted shape.
refused_shape(reversed_plus/3).
refused_shape(reversed_minus/3).
refused_shape(sum_right/2).
refused_shape(sub_right/2).
refused_shape(reversed_times/3).
refused_shape(mul_right/2).
refused_shape(horner/3).
refused_shape(count_items/3).
refused_shape(square_alias/3).

changed_code("acc: i64 = seed"-"acc: i64 = 0").
changed_code("acc += item"-"acc -= item").
changed_code("items: &[i64]"-"items: &mut [i64]").
changed_code("pub fn test_sum"-"pub fn other").
changed_code("#[partial]"-"#[total]").
changed_code("specs.PrefixSumsFit"-"specs.Other").
changed_code("total +ℤ x"-"x +ℤ total").
changed_code("foldl ("-"foldr (").

check_admission :-
    plain_pair(test_sum/3, C, S),
    plain_pair(sub_fold/3, D, T),
    plain_pair(sum_alias/3, Alias, AS),
    rattle_fold_package(sum_alias/3, Alias, AS, AF),
    memberchk('src/lib.rt'-Alias, AF),
    \+ rattle_fold_package(_, C, S, _),
    \+ rattle_fold_package(unknown_fold/3, C, S, _),
    \+ rattle_fold_package(test_sum/3, D, S, _),
    \+ rattle_fold_package(test_sum/3, C, T, _),
    \+ rattle_fold_package(test_sum/3, _, S, _),
    \+ rattle_fold_package(test_sum/3, C, _, _),
    step_code(test_sum, [], Dialect),
    \+ rattle_fold_package(test_sum/3, Dialect, S, _),
    forall(refused_shape(PI),
           (plain_pair(PI, Code, Spec), \+ rattle_fold_package(PI, Code, Spec, _))),
    forall(changed_code(Change),
           (edit(Change, C, Bad), \+ rattle_fold_package(test_sum/3, Bad, S, _))),
    edit("Fits 64 total × PrefixSumsFit"-"PrefixSumsFit", S, Final),
    \+ rattle_fold_package(test_sum/3, C, Final, _),
    edit("PrefixSumsFit"-"Other", S, Wrong),
    \+ rattle_fold_package(test_sum/3, C, Wrong, _).

check_product_admission :-
    plain_pair(mul_fold/3, C, S),
    forall(member(Change, ["acc *= item"-"acc += item",
                           "acc: i64 = seed"-"acc: i64 = 0",
                           "total *ℤ x"-"x *ℤ total",
                           "items: &[i64]"-"items: &mut [i64]",
                           "#[partial]"-"#[total]"]),
           (edit(Change, C, Bad), \+ rattle_fold_package(mul_fold/3, Bad, S, _))),
    edit("Fits 64 total × PrefixProductsFit"-"PrefixProductsFit", S, Final),
    \+ rattle_fold_package(mul_fold/3, C, Final, _),
    edit("total *ℤ x"-"total +ℤ x", S, Wrong),
    \+ rattle_fold_package(mul_fold/3, C, Wrong, _).

% These mutations retain the canonical name, to exercise the stored-clause
% check separately from the name guard. Ordinary generation still accepts
% the three arithmetic changes.
square_source_mutant(reverse,
    (sum_squares([H|T], A, S) :- B is H * H + A, sum_squares(T, B, S))).
square_source_mutant(subtract,
    (sum_squares([H|T], A, S) :- B is A - H * H, sum_squares(T, B, S))).
square_source_mutant(regroup,
    (sum_squares([H|T], A, S) :- B is (A + H) * H, sum_squares(T, B, S))).
square_source_mutant(aliased_acc,
    (sum_squares([H|T], H, S) :- B is H + H * H, sum_squares(T, B, S))).
square_source_mutant(aliased_result,
    (sum_squares([H|T], A, A) :- B is A + H * H, sum_squares(T, B, A))).
square_source_mutant(wrong_recursive_arg,
    (sum_squares([H|T], A, S) :- _B is A + H * H, sum_squares(T, A, S))).

with_square_source(Rec, Goal) :-
    with_square_clauses([sum_squares([], B, B), Rec], Goal).

with_square_clauses(Clauses, Goal) :-
    findall((sum_squares(X,A,S) :- Body), clause(sum_squares(X,A,S), Body), Saved),
    setup_call_cleanup(
        ( retractall(sum_squares(_,_,_)), maplist(assertz, Clauses) ),
        Goal,
        ( retractall(sum_squares(_,_,_)), maplist(assertz, Saved) )).

check_square_admission :-
    plain_pair(sum_squares/3, C, S),
    rattle_fold_sidecars:ordered_step(sum_squares, square),
    forall(square_source_mutant(Tag, Rec),
           with_square_source(Rec,
               ( \+ rattle_fold_sidecars:ordered_step(sum_squares, square),
                 ( memberchk(Tag, [reverse, subtract, regroup])
                 -> plain_pair(sum_squares/3, BadC, BadS),
                    \+ rattle_fold_package(sum_squares/3, BadC, BadS, _)
                 ; true ) ))),
    % Clause count, order and identity base are part of the checked shape.
    GoodRec = (sum_squares([H|T], A, R) :- N is A + H*H, sum_squares(T,N,R)),
    forall(member(Clauses, [[sum_squares([], _, 0), GoodRec],
                            [GoodRec, sum_squares([], B, B)],
                            [sum_squares([], B, B), GoodRec, sum_squares([], 0, 0)]]),
           with_square_clauses(Clauses, \+ rattle_fold_sidecars:ordered_step(sum_squares, square))),
    % A fresh ordinary result must still match the canonical generated bytes;
    % no alteration of code, mode, prefix definition, or ensures is admitted.
    forall(member(Change, ["acc += item * item"-"acc -= item * item",
                           "acc += item * item"-"acc = (acc + item) * item",
                           "acc: i64 = seed"-"acc: i64 = 0",
                           "items: &[i64]"-"items: &mut [i64]",
                           "#[partial]"-"#[total]",
                           "pub fn sum_squares"-"pub fn square_alias",
                           "total +ℤ x *ℤ x"-"total -ℤ x *ℤ x",
                           "foldl ("-"foldr ("]),
           (edit(Change, C, Bad), \+ rattle_fold_package(sum_squares/3, Bad, S, _))),
    forall(member(Change, ["\n    × Fits 64 (x *ℤ x)"-"",
                           "Fits 64 total"-"Fits 32 total",
                           "total +ℤ x *ℤ x"-"(total +ℤ x) *ℤ x",
                           "PrefixFitsAddAccMulItemItem"-"Other"]),
           (edit(Change, S, Bad), \+ rattle_fold_package(sum_squares/3, C, Bad, _))),
    plain_pair(square_alias/3, AC, AS),
    \+ rattle_fold_package(square_alias/3, AC, AS, _),
    \+ rattle_fold_package(sum_squares/3, AC, AS, _),
    plain_pair(sum_squares/3, C, S).

check_square_final_pins :-
    plain_pair(sum_squares/3, C, S),
    rattle_fold_package(sum_squares/3, C, S, Fs),
    pairs_values(Fs, Payloads),
    Payloads = [B,C,L,F,I,P],
    rattle_fold_sidecars:package_pins(square, B,C,L,F,I,P),
    forall(append(Before, [Text|After], Payloads),
           ( string_concat(Text, "\n", Tampered),
             append(Before, [Tampered|After], Changed),
             Changed = [BT,CT,LT,FT,IT,PT],
             \+ rattle_fold_sidecars:package_pins(square, BT,CT,LT,FT,IT,PT) )).

% Independent machine-range and arithmetic witnesses. No theorem admission:
% the bounded checker sees ordinary specs only; extended declarations remain
% outside its concrete fragment.
check_square_bounds :-
    Max = 9223372036854775807, Min = -9223372036854775808,
    plain_pair(sum_squares/3, C, S),
    sum_squares([2,3], 7, 20),
    sum_squares([3037000500], Min, 145474192),
    sum_squares([1], Max, 9223372036854775808),
    forall(member(Args, [[[],Min],[[0],Max],[[2,3],7],
                         [[3037000499],0],[[-3037000499],0]]),
           expect_input(C, S, step_source(sum_squares), Args, held(ok))),
    forall(member(Args, [[[3037000500],Min],[[-3037000500],Min],
                         [[1],Max],[[0,1,1],9223372036854775806]]),
           expect_input(C, S, step_source(sum_squares), Args, refused(panics))),
    edit("\n    × Fits 64 (x *ℤ x)"-"", S, Drop),
    forall(member(X, [3037000500,-3037000500]),
           expect_input(C, Drop, step_source(sum_squares), [[X],Min],
                        held(cex(panic_under_requires,overflow(mul))))),
    edit("acc += item * item"-"acc -= item * item", C, WrongOp),
    expect_input(WrongOp, S, step_source(sum_squares), [[2,3],7],
                 held(cex(ensures_violated,result(-6)))),
    expect_input(WrongOp, S, step_source(sum_squares), [[1],Min],
                 held(cex(panic_under_requires,overflow(sub)))),
    edit("acc += item * item"-"acc = (acc + item) * item", C, WrongGroup),
    expect_input(WrongGroup, S, step_source(sum_squares), [[2],1],
                 held(cex(ensures_violated,result(6)))),
    expect_input(WrongGroup, S, step_source(sum_squares), [[-1],Min],
                 held(cex(panic_under_requires,overflow(add)))),
    A is Max - 4,
    expect_input(WrongGroup, S, step_source(sum_squares), [[2],A],
                 held(cex(panic_under_requires,overflow(mul)))),
    edit("acc: i64 = seed"-"acc: i64 = 0", C, WrongSeed),
    expect_input(WrongSeed, S, step_source(sum_squares), [[],-7],
                 held(cex(ensures_violated,result(0)))),
    rattle_fold_package(sum_squares/3, C, S, Fs),
    memberchk('specs/Lib.antt'-Full, Fs),
    expect_input(C, Full, step_source(sum_squares), [[2,3],7],
                 not_in_fragment(specs_declaration)).

check_syntax :-
    forall(member(P, [test_sum,sub_fold,mul_fold,sum_alias,sum_squares]),
           (plain_pair(P/3, C, S), rattle_fold_package(P/3, C, S, Fs),
            parses(C),
            forall((member(Path-Text, Fs), file_name_extension(_, antt, Path)),
                   (antt_syntax:antt_check_text(Text, Result), Result == ok)))).

expect_input(C, S, Source, Args, Expected) :-
    classify_input(C, S, Source, Args, Actual),
    Actual == Expected.

check_bounds :-
    sub_fold([2,3], 7, 2), reversed_minus([2,3], 7, 8),
    plain_pair(test_sum/3, C, S), plain_pair(sub_fold/3, D, T),
    Max = 9223372036854775807, Min = -9223372036854775808,
    expect_input(C, S, source_sum, [[-1,1],Max], held(ok)),
    expect_input(C, S, source_sum, [[1,-1],Max], refused(panics)),
    expect_input(D, T, step_source(sub_fold), [[-1,1],Min], held(ok)),
    expect_input(D, T, step_source(sub_fold), [[1,-1],Min], refused(panics)),
    edit("acc -= item"-"acc = item - acc", D, Rev),
    \+ rattle_fold_package(sub_fold/3, Rev, T, _),
    expect_input(Rev, T, step_source(sub_fold), [[2,3],7], held(cex(ensures_violated,result(8)))),
    expect_input(Rev, T, step_source(sub_fold), [[0],Min], held(cex(panic_under_requires,overflow(sub)))).

check_product_bounds :-
    mul_fold([2,-3,-4], 7, 168), reversed_times([2,-3,-4], 7, 168),
    plain_pair(mul_fold/3, C, S),
    Max = 9223372036854775807, Min = -9223372036854775808,
    edit("Fits 64 total × PrefixProductsFit"-"PrefixProductsFit", S, Final),
    forall(member([X,A], [[2,Max],[-1,Min]]),
           (expect_input(C, S, step_source(mul_fold), [[0,X],A], held(ok)),
            expect_input(C, S, step_source(mul_fold), [[X,0],A], refused(panics)),
            expect_input(C, Final, step_source(mul_fold), [[X,0],A],
                         held(cex(panic_under_requires,overflow(mul)))))).

run_sidecar_tests :-
    forall(member(Test, [check_package(test_sum),check_package(sub_fold),check_package(mul_fold),
                         check_package(sum_squares),check_admission,
                         check_product_admission,check_square_admission,check_square_final_pins]),
           (call(Test) -> pass(Test) ; throw(error(sidecar_check_failed(Test),_)))),
    nb_setval(rattle_failed, false),
    maraca_check('Rattle fold sidecars: plain code and AnTT syntax', check_syntax),
    maraca_check('Rattle fold sidecars: boundary and operand-order witnesses', check_bounds),
    maraca_check('Rattle fold sidecars: product prefix overflow before zero', check_product_bounds),
    maraca_check('Rattle fold sidecars: square and addition bounds, targeted arithmetic mutants', check_square_bounds),
    nb_getval(rattle_failed, false).
