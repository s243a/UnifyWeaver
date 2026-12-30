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
refused_shape(sum_squares/3).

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

check_syntax :-
    forall(member(P, [test_sum,sub_fold,mul_fold,sum_alias]),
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
                         check_admission,check_product_admission]),
           (call(Test) -> pass(Test) ; throw(error(sidecar_check_failed(Test),_)))),
    nb_setval(rattle_failed, false),
    maraca_check('Rattle fold sidecars: plain code and AnTT syntax', check_syntax),
    maraca_check('Rattle fold sidecars: boundary and operand-order witnesses', check_bounds),
    maraca_check('Rattle fold sidecars: product prefix overflow before zero', check_product_bounds),
    nb_getval(rattle_failed, false).
