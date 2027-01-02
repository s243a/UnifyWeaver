:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
%
% test_wam_rust_number_types.pl
%
% An integer and a float stay apart in arithmetic on the Rust WAM target. Every
% expression was evaluated as a float, and a whole result became an integer, so
% X is 2.0 * 1.5 gave 3 and X is 9007199254740992 + 1 gave 9007199254740992.
% See docs/reports/wam_rust_number_types.md.
%
% Every query xn_t_<Name>/0 runs on both machines: `value` (WamState) and
% `cells` (UW_WAM_CELLS=1: the heap-cell machine, CellWam). Whether it succeeds
% is compared with SWI-Prolog running the SAME clauses in this process. The
% xn_all_<Op> queries check every pair of numbers in xn_num/2 against the
% results that SWI-Prolog gives here, and must succeed.
%
%   swipl -q -g run_tests -t halt tests/test_wam_rust_number_types.pl

:- module(test_wam_rust_number_types, [test_wam_rust_number_types/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [delete_directory_and_contents/1]).
:- use_module(library(process)).
:- use_module(library(readutil)).
:- use_module('../src/unifyweaver/targets/wam_rust_target',
              [write_wam_rust_project/3]).

:- discontiguous xn_clause/1, xn_wrong/1, xn_own/1.

% ---------------------------------------------------------------------
% Every operator on every pair of numbers.
% ---------------------------------------------------------------------

xn_numbers(Ns) :-
    xn_common(Common),
    append(Common, [63, 64, -64, 12, 0.49999999999999994, 4503599627370497.5, -2.5, 1.0e19,
                    9223372036854774784.0, -9223372036854775808.0, 1000, 0.3], Ns).
xn_common([0, 1, 2, -1, -7, 3, 10, 9007199254740993, 9223372036854775807,
           -9223372036854775808, 0.0, -0.0, 1.0, 2.0, -3.0, 2.5, -0.5, 1.0e17]).
% `**` of large floats is not exact.
xn_small([0, 1, 2, -1, -7, 3, 10, 0.0, -0.0, 1.0, 2.0, -3.0, 2.5]).

xn_op2(add, +).
xn_op2(sub, -).
xn_op2(mul, *).
xn_op2(div, /).
xn_op2(idiv, //).
xn_op2(mod, mod).
xn_op2(pow, **).
xn_op2(hat, ^).
xn_op2(max, max).
xn_op2(min, min).
xn_op2(rem, rem).
xn_op2(div_floor, div).
xn_op2(band, /\).
xn_op2(bor, \/).
xn_op2(xor, xor).
xn_op2(shl, <<).
xn_op2(shr, >>).
xn_op2(gcd, gcd).
xn_op2(lcm, lcm).
xn_op2(getbit, getbit).
xn_op2(copysign, copysign).
xn_op2(atan2, atan2).
xn_op2(atan_2, atan).
xn_op1(neg, -).
xn_op1(abs, abs).
xn_op1(Name, Name) :-
    member(Name, [sign, float, integer, truncate, round, ceiling, ceil, floor, float_integer_part,
                  float_fractional_part, msb, lsb, popcount, eval]).
xn_op1(plus, +).
xn_op1(bnot, \).
xn_op1(Name, Name) :- xn_near(Name), \+ xn_op2(Name, _).
% The last digit of these is the C library's, or Rust's: they may differ by it.
xn_near(Name) :-
    member(Name, [sqrt, exp, log, log10, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh,
                  asinh, acosh, atanh, atan2, atan_2]).
% The numbers that an operator is checked on.
xn_domain(Name, Ns) :-
    (   memberchk(Name, [pow, hat])
    ->  xn_small(Ns)
    ;   memberchk(Name, [rem, div_floor, band, bor, xor, shl, shr, gcd, lcm, getbit])
    ->  Ns = [0, 1, 2, -1, -7, 3, 10, 9007199254740993, 9223372036854775807,
              -9223372036854775808, 2.0, 63, 64, -64, 12]
    ;   memberchk(Name, [atan2, atan_2, copysign])
    ->  Ns = [0, 1, -7, 9223372036854775807, -9223372036854775808, 0.0, -0.0, -3.0, 2.5]
    ;   xn_op1(Name, _)
    ->  xn_numbers(Ns)
    ;   xn_common(Ns)
    ).
xn_rel(lt, <).
xn_rel(gt, >).
xn_rel(le, =<).
xn_rel(ge, >=).
xn_rel(eq, =:=).
xn_rel(ne, =\=).

xn_clause(xn_num(I, N)) :- xn_numbers(Ns), nth1(I, Ns, N).

% The result of SWI-Prolog, `none` where it gives an error. An integer past 64
% bits has no result here either: the evaluation fails (see xn_clause/1 for
% xn_t_big_*).
xn_result(E, R) :-
    (   catch(X is E, _, fail)
    ->  (   integer(X), ( X > 9223372036854775807 ; X < -9223372036854775808 )
        ->  R = none
        ;   R = X
        )
    ;   R = none
    ).

xn_clause(xn_want(Name, I, J, R)) :-
    xn_numbers(Ns),
    xn_op2(Name, Op),
    xn_domain(Name, Domain),
    nth1(I, Ns, A), memberchk(A, Domain),
    nth1(J, Ns, B), memberchk(B, Domain),
    \+ xn_differs(Op, A, B),
    E =.. [Op, A, B],
    xn_result(E, R0),
    ( xn_float_power(Op, A, B, R0) -> R is float(R0) ; R = R0 ).
xn_clause(xn_want(Name, I, 1, R)) :-
    xn_numbers(Ns),
    xn_op1(Name, Op),
    nth1(I, Ns, A),
    E =.. [Op, A],
    xn_result(E, R).
xn_clause(xn_want(Name, I, J, R)) :-
    xn_numbers(Ns),
    xn_rel(Name, Op),
    xn_domain(Name, Domain),
    nth1(I, Ns, A), memberchk(A, Domain),
    nth1(J, Ns, B), memberchk(B, Domain),
    G =.. [Op, A, B],
    ( call(G) -> R = yes ; R = no ).

% This division crashes SWI-Prolog 9.0.
xn_differs(/, -9223372036854775808, -1).
% A shift to the left by a great number: SWI-Prolog 9.0 takes some bits of the
% count only (1 << 9007199254740993 is 2), or runs out of memory. See the unit
% test of the shifts.
xn_differs(<<, _, B) :- integer(B), abs(B) > 64.
xn_differs(>>, _, B) :- integer(B), B < -64.

% With a float operand a power is a float here. SWI-Prolog 9.0 gives an integer
% for some of these, such as 1 for 2.5 ** 0.0 and for 1 ** 2.5.
xn_float_power(Op, A, B, R) :- memberchk(Op, [**, ^]), integer(R), ( float(A) -> true ; float(B) ).

xn_clause((Head :- Body)) :-
    xn_op2(Name, Op),
    atom_concat(xn_do_, Name, Do),
    Head =.. [Do, A, B, R],
    E =.. [Op, A, B],
    Body = (R is E, !).
xn_clause((Head :- Body)) :-
    xn_op1(Name, Op),
    atom_concat(xn_do_, Name, Do),
    Head =.. [Do, A, _, R],
    E =.. [Op, A],
    Body = (R is E, !).
xn_clause((Head :- Body)) :-
    xn_rel(Name, Op),
    atom_concat(xn_do_, Name, Do),
    Head =.. [Do, A, B, yes],
    G =.. [Op, A, B],
    Body = (G, !).
xn_clause(Head) :-
    ( xn_op2(Name, _), R = none ; xn_op1(Name, _), R = none ; xn_rel(Name, _), R = no ),
    atom_concat(xn_do_, Name, Do),
    Head =.. [Do, _, _, R].
xn_clause((xn_agree(R, W) :- R == W, !)).
xn_clause((xn_agree(R, W) :- float(R), float(W), W =\= 0, abs(R - W) =< 1.0e-14 * abs(W))).
xn_clause((Bad :- xn_want(Name, I, J, W), xn_num(I, A), xn_num(J, B), Goal, Differ)) :-
    xn_name(Name),
    atom_concat(xn_bad_, Name, Bad),
    atom_concat(xn_do_, Name, Do),
    Goal =.. [Do, A, B, R],
    ( xn_near(Name) -> Differ = (\+ xn_agree(R, W)) ; Differ = (R \== W) ).
% No wrong row, and as many rows as there should be: a grid that lost its rows
% does not pass.
xn_clause((All :- \+ Bad, aggregate_all(count, ( xn_want(Name, I, J, _), xn_num(I, A), xn_num(J, B), Goal ), Rows),
           Rows == Want)) :-
    xn_name(Name),
    ( xn_rows(Name, Want) -> true ; Want = not_listed ),
    atom_concat(xn_bad_, Name, Bad),
    atom_concat(xn_all_, Name, All),
    atom_concat(xn_do_, Name, Do),
    Goal =.. [Do, A, B, _].

% How many rows the grid has for each name, written out.
xn_rows(Name, 324) :- member(Name, [add, sub, mul, idiv, mod, max, min, lt, gt, le, ge, eq, ne]).
xn_rows(div, 323).
xn_rows(Name, 169) :- member(Name, [pow, hat]).
xn_rows(Name, 225) :- member(Name, [rem, div_floor, band, bor, xor, gcd, lcm, getbit]).
xn_rows(shl, 180).
xn_rows(shr, 210).
xn_rows(Name, 81) :- member(Name, [copysign, atan2, atan_2]).
xn_rows(Name, 30) :-
    member(Name, [neg, abs, plus, bnot, sign, float, integer, truncate, round, ceiling, ceil, floor,
                  float_integer_part, float_fractional_part, msb, lsb, popcount, eval, sqrt, exp, log,
                  log10, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, atanh]).

xn_name(Name) :- ( xn_op2(Name, _) ; xn_op1(Name, _) ; xn_rel(Name, _) ).

% ---------------------------------------------------------------------
% Single queries.
% ---------------------------------------------------------------------

xn_clause(xn_f(three, 3.0)).
xn_clause(xn_f(ithree, 3)).
xn_clause(xn_kind(3, integer)).
xn_clause(xn_kind(3.0, float)).
xn_clause((xn_same(X, X))).
xn_clause((xn_count(0, A, A) :- !)).
xn_clause((xn_count(N, A, R) :- M is N - 1, B is A + 1, xn_count(M, B, R))).
xn_clause((xn_len([], 0))).
xn_clause((xn_len([_|T], N) :- xn_len(T, M), N is M + 1)).
xn_clause((xn_flen([], 0.0))).
xn_clause((xn_flen([_|T], N) :- xn_flen(T, M), N is M + 1)).
xn_clause((xn_fact(0, 1) :- !)).
xn_clause((xn_fact(N, F) :- M is N - 1, xn_fact(M, G), F is N * G)).

% A result, where it goes next.
xn_clause((xn_t_whole :- X is 2.0 * 1.5, X == 3.0)).
xn_clause((xn_t_whole_int :- X is 2.0 * 1.5, X == 3)).
xn_clause((xn_t_unify :- X is 2.0 * 1.5, X = 3.0)).
xn_clause((xn_t_unify_int :- X is 2.0 * 1.5, X = 3)).
xn_clause((xn_t_float :- X is 2.0 * 1.5, float(X), number(X), \+ integer(X))).
xn_clause((xn_t_int :- X is 2 * 2, integer(X), \+ float(X))).
xn_clause((xn_t_head :- X is 1 + 2.0, xn_kind(X, float))).
xn_clause((xn_t_head_int :- X is 1 + 2, xn_kind(X, integer))).
xn_clause((xn_t_heads :- X is 6 / 2.0, findall(K, xn_kind(X, K), [float]))).
xn_clause((xn_t_member :- X is 3.0 * 1, member(X, [1, 3, 3.0]), !)).
xn_clause((xn_t_memberchk :- X is 3.0 * 1, memberchk(X, [1, 3]))).
xn_clause((xn_t_sort :- X is 1.0 + 2, sort([X, 3], L), length(L, 2))).
xn_clause((xn_t_nested :- X is (1 + 2) * 1.0 - 3, X == 0.0)).
xn_clause((xn_t_nested_int :- X is (7 // 2 + 5 mod 3) * 2, X == 10)).
xn_clause((xn_t_var :- E = 2.0 * 2, X is E, X == 4.0)).
xn_clause((xn_t_call :- G = (X is 2.0 * 2), call(G), X == 4.0)).
xn_clause((xn_t_plain :- X is 3.0, X == 3.0)).
xn_clause((xn_t_plain_int :- X is 3, X == 3)).
xn_clause((xn_t_count :- xn_count(5, 0, X), X == 5)).
xn_clause((xn_t_count_f :- xn_count(5, 0.0, X), X == 5.0)).
xn_clause((xn_t_count_big :- xn_count(3, 9007199254740992, X), X == 9007199254740995)).
xn_clause((xn_t_len :- xn_len([a, b, c], N), N == 3)).
xn_clause((xn_t_len_f :- xn_flen([a, b, c], N), N == 3.0)).
xn_clause((xn_t_fact :- xn_fact(20, F), F == 2432902008176640000)).

% A number on the left.
xn_clause((xn_t_left_f :- 3.0 is 1 + 2.0)).
xn_clause((xn_t_left_i :- 3 is 1 + 2)).
xn_clause((xn_t_left_fi :- 3.0 is 1 + 2)).
xn_clause((xn_t_left_if :- 3 is 1 + 2.0)).
xn_clause((xn_t_left_bound_f :- xn_f(three, X), X is 3)).
xn_clause((xn_t_left_bound_i :- xn_f(ithree, X), X is 3.0)).
xn_clause((xn_t_left_big :- 9007199254740992 is 9007199254740992 + 1)).
xn_clause((xn_t_left_mz :- 0.0 is 0 * -1.0)).

% The numbers of aggregate_all/3.
xn_clause((xn_t_agg_sum :- aggregate_all(sum(Y * 1.0), member(Y, [1, 2]), S), S == 3.0)).
xn_clause((xn_t_agg_sum_int :- aggregate_all(sum(Y * 2), member(Y, [1, 2]), S), S == 6)).
xn_clause((xn_t_agg_max :- aggregate_all(max(Y / 2.0), member(Y, [2, 4]), S), S == 2.0)).
xn_clause((xn_t_agg_min :- aggregate_all(min(Y / 2), member(Y, [2, 4]), S), S == 1)).
xn_clause((xn_t_agg_call :- G = aggregate_all(sum(Y * 1.5), member(Y, [2, 4]), S), call(G), S == 9.0)).
xn_clause((xn_t_agg_call_max :- G = aggregate_all(max(Y + 9007199254740992), member(Y, [0, 1]), S), call(G), S == 9007199254740993)).
xn_clause((xn_t_agg_call_pair :- G = aggregate_all(max(Y, w), member(Y, [1, 3.0, 2]), S), call(G), S == max(3.0, w))).
xn_clause((xn_t_agg_findall :- findall(X, (member(Y, [1, 2]), X is Y * 2.0), L), L == [2.0, 4.0])).

% The text of a float, and back.
xn_clause((xn_back(F) :- atom_number(A, F), atom_number(A, G), F == G)).
xn_clause((xn_t_text :- X is 2.0 * 1.5, atom_number(A, X), A == '3.0')).
xn_clause((xn_t_text_int :- X is 2 * 2, atom_number(A, X), A == '4')).
xn_clause((xn_t_text_len :- X is 2.0 * 1.5, atom_length(X, 3))).
xn_clause((xn_t_text_concat :- X is 2.0 * 1.5, atom_concat(v, X, A), A == 'v3.0')).
xn_clause((xn_t_text_term :- X is 2.0 * 1.5, term_to_atom(g(X), A), A == 'g(3.0)')).
xn_clause((xn_t_text_back :- xn_back(3.0), xn_back(-0.0), xn_back(0.1), xn_back(1.0e17), xn_back(1.0e300), xn_back(5.0e-324), xn_back(-2.5e-7), xn_back(123456789012345680.0))).
xn_clause((Head :- xn_back_text(F, A))) :-
    nth1(I, [3.0, -3.0, 0.0, -0.0, 0.5, 100.0, 12.25, 100000000000000.0, 123456789012345.6,
             1234567890123456.8, 0.001, 0.0001, 0.00012, 1.0e-5, -1.25e-7, 5.0e-324,
             0.30000000000000004, 0.3333333333333333], F),
    atom_number(A, F),
    atom_concat(xn_t_text_, I, Head).
xn_clause((xn_back_text(F, A) :- atom_number(B, F), B == A, atom_number(A, G), G == F)).
xn_clause((xn_t_print_term :- X is 2.0 * 1.5, Y is 2 * 2, term_to_atom(g(h(X, Y), [X]), A), write(A), nl)).
xn_clause((xn_t_print :- X is 2.0 * 1.5, Y is 2 * 2, write(printed(X, Y)), nl, format("formatted ~w ~a~n", [X, Y]))).

% max(X, W) and min(X, W): the first of the greatest or least numbers. Direct and
% through call/1.
xn_clause((xn_pairs(up, [9007199254740992-a, 9007199254740993-b]))).
xn_clause((xn_pairs(down, [9007199254740993-a, 9007199254740992-b]))).
xn_clause((xn_pairs(int_float, [2-a, 2.0-b, 2-c]))).
xn_clause((xn_pairs(float_int, [2.0-a, 2-b]))).
xn_clause((xn_pairs(mixed, [1-a, 2.5-b, 2-c, -0.5-d]))).
xn_pair(up, max(9007199254740993, b), min(9007199254740992, a)).
xn_pair(down, max(9007199254740993, a), min(9007199254740992, b)).
xn_pair(int_float, max(2, a), min(2, a)).
xn_pair(float_int, max(2.0, a), min(2.0, a)).
xn_pair(mixed, max(2.5, b), min(-0.5, d)).
xn_clause((Head :- xn_pairs(P, L), aggregate_all(max(X, W), member(X-W, L), R), R == Max,
           aggregate_all(min(X1, W1), member(X1-W1, L), R1), R1 == Min)) :-
    xn_pair(P, Max, Min),
    atom_concat(xn_t_pair_, P, Head).
xn_clause((Head :- xn_pairs(P, L), G = aggregate_all(max(X, W), member(X-W, L), R), call(G), R == Max,
           G1 = aggregate_all(min(X1, W1), member(X1-W1, L), R1), call(G1), R1 == Min)) :-
    xn_pair(P, Max, Min),
    atom_concat(xn_t_pair_call_, P, Head).
xn_clause((xn_t_agg_max_big :- aggregate_all(max(Y), member(Y, [9007199254740992, 9007199254740993]), S), S == 9007199254740993)).
xn_clause((xn_t_agg_min_big :- G = aggregate_all(min(Y), member(Y, [9007199254740993, 9007199254740992]), S), call(G), S == 9007199254740992)).

% number_string/2, and numbers inside terms.
xn_clause((xn_t_string :- X is 2.0 * 1.5, number_string(X, S), atom_length(S, 3), number_string(Y, S), Y == 3.0)).
xn_clause((xn_t_string_int :- X is 2 * 2, number_string(X, S), atom_length(S, 1), number_string(Y, S), Y == 4)).
xn_clause((xn_t_string_exp :- number_string(1.0e-5, S), number_string(Y, S), Y == 1.0e-5, atom_length(S, 6))).

% Past 64 bits an integer result is no number here, also in the middle of an
% expression: is/2 and the comparisons fail, as they do for a zero divisor. They
% never go on with a float. SWI-Prolog has the exact integer, and its answer to
% these is pinned as different.
xn_clause((xn_max(9223372036854775807))).
xn_clause((xn_min(-9223372036854775808))).
xn_clause((xn_t_big_sum :- xn_max(M), X is M + 1, X > 0)).
xn_clause((xn_t_big_middle :- xn_max(M), X is (M + 1) - 1, X == M)).
xn_clause((xn_t_big_call :- xn_max(M), G = (X is (M + 1) - 1), call(G), X == M)).
xn_clause((xn_t_big_neg :- xn_min(M), X is -M, X > 0)).
xn_clause((xn_t_big_abs :- xn_min(M), X is abs(M), X > 0)).
xn_clause((xn_t_big_idiv :- xn_min(M), X is M // -1, X > 0)).
xn_clause((xn_t_big_mul :- xn_max(M), X is M * 2 - M, X > 0)).
xn_clause((xn_t_big_pow :- X is 2 ** 64, X > 0)).
xn_clause((xn_t_big_pow_odd :- X is -3 ** 41, X < 0)).
xn_clause((xn_t_big_compare :- xn_max(M), M + 1 > M)).
xn_clause((xn_t_big_compare_call :- xn_max(M), G = (M + 1 > M), call(G))).
xn_clause((xn_t_big_fact :- xn_fact(21, F), F > 0)).
xn_clause((xn_t_big_agg :- xn_max(M), aggregate_all(max(M + Y), member(Y, [0, 1]), S), S > M)).
xn_wrong(xn_t_big_sum).
xn_wrong(xn_t_big_middle).
xn_wrong(xn_t_big_call).
xn_wrong(xn_t_big_neg).
xn_wrong(xn_t_big_abs).
xn_wrong(xn_t_big_idiv).
xn_wrong(xn_t_big_mul).
xn_wrong(xn_t_big_pow).
xn_wrong(xn_t_big_pow_odd).
xn_wrong(xn_t_big_compare).
xn_wrong(xn_t_big_compare_call).
xn_wrong(xn_t_big_fact).
xn_wrong(xn_t_big_agg).
% An aggregate with an answer that has no number has none itself, wherever that
% answer stands, direct and through call/1. It fails: no partial result.
xn_list(after, [0, 1]).
xn_list(before, [1, 0]).
xn_list(between, [0, 1, -1]).
xn_list(all, [1, 2]).
xn_clause((Head :- xn_max(M), Goal, number(S))) :-
    xn_list(Where, L),
    member(Kind, [max, min, sum]),
    Spec =.. [Kind, M + Y],
    Agg = aggregate_all(Spec, member(Y, L), S),
    (   Call = direct, Goal = Agg ; Call = call, Goal = ( G = Agg, call(G) ) ),
    atomic_list_concat([xn_t_none, Kind, Where, Call], '_', Head).
xn_wrong(Q) :- xn_clause((Q :- _)), atom(Q), sub_atom(Q, 0, _, _, xn_t_none_).
% The same with the evaluation as the last goal of the aggregate.
xn_clause((xn_t_none_is :- xn_max(M), aggregate_all(max(V), (member(Y, [0, 1]), V is M + Y), S), number(S))).
% A zero divisor, an error in SWI-Prolog.
xn_clause((xn_t_zero_max :- aggregate_all(max(6 / Y), member(Y, [1, 0, 2]), S), number(S))).
xn_clause((xn_t_zero_sum :- aggregate_all(sum(6 // Y), member(Y, [1, 0]), S), number(S))).
xn_clause((xn_t_zero_call :- G = aggregate_all(sum(6 / Y), member(Y, [0, 1]), S), call(G), number(S))).
xn_clause((xn_t_zero_all :- aggregate_all(sum(6 / Y), member(Y, [0, 0]), S), number(S))).
% No answers at all.
xn_clause((xn_t_empty_sum :- aggregate_all(sum(Y + 1), member(Y, []), S), S == 0)).
xn_clause((xn_t_empty_max :- aggregate_all(max(Y + 1), member(Y, []), S), number(S))).
% The result stays unbound, and the goals before the aggregate go on.
xn_clause((xn_t_then_else :- xn_max(M), ( aggregate_all(max(M + Y), member(Y, [0, 1]), S), S == M ; S = none ), S == none)).
xn_clause((xn_t_then_next :- xn_max(M), member(Z, [1, 0]), aggregate_all(max(M + Y), member(Y, [0, Z]), S), S == M)).
xn_clause((xn_some(Z, S) :- xn_max(M), member(Z, [0, 1, 0]), aggregate_all(max(M + Y), member(Y, [0, Z]), S))).
xn_clause((xn_t_then_findall :- xn_max(M), findall(S, xn_some(_, S), L), L == [M, M])).
xn_clause((xn_t_then_inner :- xn_max(M), findall(Z-S, (member(Z, [0, 1, 0]), aggregate_all(max(M + Y), member(Y, [0, Z]), S)), L), L == [0-M, 0-M])).
xn_clause((xn_t_then_count :- xn_max(M), aggregate_all(sum(Z + 1), (member(Z, [0, 1, 0]), aggregate_all(max(M + Y), member(Y, [0, Z]), _)), N), N == 2)).
% SWI-Prolog has a maximum for the middle one too.
xn_wrong(xn_t_then_findall).
xn_wrong(xn_t_then_inner).
xn_wrong(xn_t_then_count).
% At the edge, and with a float, there is a result.
xn_clause((xn_t_edge :- xn_max(M), xn_min(N), X is M - 1 + 1, X == M, Y is N + 1 - 1, Y == N)).
xn_clause((xn_t_edge_mod :- xn_min(N), X is N mod -1, X == 0)).
xn_clause((xn_t_edge_pow :- X is 2 ** 62, X == 4611686018427387904, Y is -2 ** 63, xn_min(Y))).
xn_clause((xn_t_edge_float :- X is 2.0 ** 64, X > 1.8e19, Y is 9223372036854775807 + 1.0, float(Y))).
% An infinity or a NaN is an error in SWI-Prolog, a number here.
xn_clause((xn_t_inf :- X is 1.0e300 * 1.0e300, X > 0)).
xn_wrong(xn_t_inf).

% ---------------------------------------------------------------------
% The other functions, and named numbers.
% ---------------------------------------------------------------------

xn_clause((xn_t_fn_max :- X is max(2, 3), X == 3)).
xn_clause((xn_t_fn_nested :- X is floor(sqrt(17)) + max(1, 2.0), X == 6.0)).
xn_clause((xn_t_fn_compare :- max(3, 4) > pi, min(3, 4) < pi)).
xn_clause((xn_t_fn_equal :- sqrt(16) =:= 4, gcd(12, 18) =:= 6)).
xn_clause((xn_t_fn_call :- G = (X is max(2, 3)), call(G), X == 3)).
xn_clause((xn_t_fn_var :- E = max(Y, 3), Y = 7, X is E, X == 7)).
xn_clause((xn_t_fn_agg :- aggregate_all(max(abs(Y)), member(Y, [1, -3, 2]), S), S == 3)).
xn_clause((xn_t_fn_sum :- aggregate_all(sum(max(Y, 2)), member(Y, [1, 2, 3]), S), S == 7)).
xn_clause((xn_t_fn_left :- 3 is max(2, 3))).
xn_clause((xn_t_fn_left_f :- 4 is sqrt(16))).
xn_clause((xn_t_name_pi :- X is pi, X > 3.1415926, X < 3.1415927)).
xn_clause((xn_t_name_e :- X is e, X > 2.7182818, X < 2.7182819)).
xn_clause((xn_t_name_epsilon :- X is epsilon, X > 0, 1.0 + X > 1.0, 1.0 + X / 2 =:= 1.0)).
xn_clause((xn_t_name_inf :- X is inf, X > 1.0e308, -X < -1.0e308)).
xn_clause((xn_t_name_nan :- X is nan, \+ X =:= X)).
xn_clause((xn_t_name_sum :- aggregate_all(sum(pi), member(_, [a, b]), S), S > 6.28, S < 6.29)).
xn_clause((xn_t_name_arg :- E = pi, X is E + 1, X > 4.14, X < 4.15)).
xn_clause((xn_t_name_next :- X = pi, Y is X + 1, Z is Y - 1, Z > 3.14)).
xn_clause((xn_t_nan_max :- X is max(nan, 1), \+ X =:= X, Y is max(1.5, nan), \+ Y =:= Y, Z is min(nan, 1), \+ Z =:= Z)).
xn_own(xn_t_nan_max).
xn_clause((xn_t_nan_sign :- X is sign(nan), \+ X =:= X)).
% Infinities, NaNs, zeros with a sign, and neighbours that are one float. `same` is
% the result of SWI-Prolog (9.0.4 and 9.2.9) with its default flags, `none` where it gives an
% error; the others are what this target gives instead:
% - `+ - * / **`, and `^` which is another name of `**`, give infinities and NaNs (a
%   power no NaN).
% - a power with a float is a float.
% - what gives an integer has no number for an infinity or a NaN. SWI-Prolog
%   gives the infinity or the NaN itself.
xn_special(E, same) :-
    member(E, [max(9007199254740993, 9007199254740992.0), max(9007199254740992.0, 9007199254740993),
               min(9007199254740993, 9007199254740992.0), min(9007199254740992.0, 9007199254740993),
               max(9007199254740993, 9007199254740992), min(9007199254740993, 9007199254740992),
               max(0.0, -0.0), max(-0.0, 0.0), min(0.0, -0.0), min(-0.0, 0.0), max(0, -0.0),
               max(-0.0, 0), min(0, -0.0), min(-0.0, 0), max(0, 0.0), min(0, 0.0),
               max(nan, nan), min(nan, nan),
               max(inf, 1), min(inf, 1), max(-inf, 1), min(-inf, 2.5),
               sign(inf), sign(-inf), sign(nan), sign(-0.0), abs(-inf), -nan, +inf, eval(nan),
               float_fractional_part(inf), float_fractional_part(-inf), float_fractional_part(nan),
               float_fractional_part(-0.0), float_integer_part(inf), float_integer_part(-inf),
               float_integer_part(nan), float(inf), float(nan),
               copysign(1, -0.0), copysign(inf, -inf), copysign(2, nan), copysign(nan, -1.0),
               atan2(0.0, -0.0), atan2(-0.0, 0.0), atan2(0, 0), atan2(inf, inf), atan2(nan, 1),
               atan(1, inf), 2.0 ^ 1023, 0.0 ^ -1, 0.0 ** -1, 0 ^ -1, 0 ** -1, (-8.0) ^ 0.5, nan ^ 1,
               1 / 0.0, 0 / 0.0, 0.0 / 0]).
xn_special(E, same) :-
    member(F, [sqrt, exp, log, log10, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh,
               acosh, atanh]),
    member(A, [inf, -inf, nan]),
    E =.. [F, A].
xn_special(E, none) :-
    member(F, [integer, truncate, round, ceiling, ceil, floor]),
    member(A, [inf, -inf, nan]),
    E =.. [F, A].
xn_special(E, W) :-
    member(E0-W, [(2.0 ^ 1024)-inf, ((-2.0) ^ 1025)-ninf, (inf ^ 2)-inf, (inf ^ -1)-0.0, (-inf ^ 3)-ninf,
                  (2.0 ^ inf)-inf, (0.5 ^ inf)-0.0, (inf ^ 0)-1.0, (nan ^ 0)-1.0, (1 ^ nan)-1.0]),
    E0 =.. [_, A, B],
    member(Op, [^, **]),
    E =.. [Op, A, B].
% A NaN is the greatest and the least: the result of SWI-Prolog 9.2. SWI-Prolog 9.0
% gives the other number.
xn_special(E, newer(nan)) :-
    member(E, [max(nan, 1), max(1, nan), min(1, nan), min(nan, 1), max(1.5, nan), min(nan, 1.5),
               max(inf, nan), min(-inf, nan)]).
xn_special(1.0e308 * 10, inf).
xn_special(inf + 1, inf).
xn_special(inf - inf, nan).
xn_special(inf * 0, nan).
xn_special(inf / inf, nan).
% A number as `==` can compare it.
xn_clause((xn_seen(X, nan) :- \+ X =:= X, !)).
xn_clause((xn_seen(X, inf) :- X > 1.7976931348623157e308, !)).
xn_clause((xn_seen(X, ninf) :- X < -1.7976931348623157e308, !)).
xn_clause(xn_seen(X, X)).
xn_special_goal(E, Want, ( catch(X is E, _, fail) -> xn_seen(X, K), K == Want ; Want == none )).
xn_clause((Head :- Goal)) :-
    findall(E-W, xn_special(E, W), Es),
    nth1(I, Es, E-W),
    (   W = newer(Want)
    ->  true
    ;   W \== same
    ->  Want = W
    ;   catch(X is E, _, fail)
    ->  once(xn_seen_here(X, Want))
    ;   Want = none
    ),
    xn_special_goal(E, Want, Goal),
    atom_concat(xn_t_special_, I, Head).
xn_seen_here(X, nan) :- X =\= X.
xn_seen_here(X, inf) :- X =:= inf.
xn_seen_here(X, ninf) :- X =:= -inf.
xn_seen_here(X, X).
xn_wrong(Head) :-
    findall(W, xn_special(_, W), Ws),
    nth1(I, Ws, W),
    W \== same,
    W \= newer(_),
    atom_concat(xn_t_special_, I, Head).
% What this target gives, whatever the version of SWI-Prolog.
xn_own(Head) :-
    findall(W, xn_special(_, W), Ws),
    nth1(I, Ws, newer(_)),
    atom_concat(xn_t_special_, I, Head).

% No number: an error in SWI-Prolog, a failure here.
xn_clause((Head :- catch(X is E, _, fail), number(X))) :-
    nth1(I, [sqrt(-1), log(0), log(0.0), log(-1), exp(1000), acos(2), asin(-2), acosh(0.5), atanh(1),
             atanh(2), sinh(1000), sin(inf), sin(nan), sqrt(inf), float_integer_part(inf), msb(0), lsb(0),
             popcount(-1), getbit(-1, 0), gcd(4.0, 2), 7.0 rem 2, 7 rem 0, 7.0 div 2, 7 div 0, 2.0 << 1,
             \ 2.0, 0 ^ -1, 0.0 ^ -1, (-8.0) ^ (1 / 3), (-8) ** 0.5, 6.0 /\ 3, foo(1), foo(1, 2), foo,
             max(a, 1), sqrt(_)], E),
    atom_concat(xn_t_no_number_, I, Head).
% Left out here: each is a number in SWI-Prolog.
xn_clause((Head :- X is E, number(X))) :-
    nth1(I, [cputime, random(10), random_float, erf(0.5), erfc(0.5), lgamma(3.0), powm(2, 3, 5),
             nexttoward(1, 2), truncate(1.0e19), gcd(-9223372036854775808, 0), 1 << 64], E),
    atom_concat(xn_t_left_out_, I, Head).
xn_wrong(Q) :- xn_clause((Q :- _)), atom(Q), sub_atom(Q, 0, _, _, xn_t_left_out_).

% ---------------------------------------------------------------------
% Install, build and run.
% ---------------------------------------------------------------------

xn_preds(Ps) :-
    findall(user:N/A, ( xn_clause(C), ( C = (H :- _) -> true ; H = C ), functor(H, N, A) ), Ps0),
    sort(Ps0, Ps).

xn_queries(Qs) :-
    xn_preds(Ps),
    findall(N, ( member(user:N/0, Ps), ( sub_atom(N, 0, _, _, xn_t_) ; sub_atom(N, 0, _, _, xn_all_) ) ), Qs).

xn_install :-
    xn_preds(Ps),
    forall(member(user:N/A, Ps), ( functor(H, N, A), retractall(user:H) )),
    forall(xn_clause(C), assertz(user:C)).

xn_machine(value, []).
xn_machine(cells, ['UW_WAM_CELLS'='1']).

cargo_available :-
    catch(( process_create(path(cargo), ['--version'],
                           [stdout(null), stderr(null), process(P)]),
            process_wait(P, exit(0)) ), _, fail).

xn_dir('output/test_wam_rust_number_types').

xn_main("use std::env;
use uw_xn::state::WamState;
use uw_xn::{shared_wam_program, setup_foreign_predicates};

// Runs each query named on the command line on a machine of its own. The first
// line names the engine, from the runtime's own switch.
fn main() {
    let cells = uw_xn::state::cell_wam::delegate_top_level();
    println!(\"engine={}\", if cells { \"cells\" } else { \"value\" });
    let (code, labels) = shared_wam_program();
    for key in env::args().skip(1) {
        let mut vm = WamState::new(code.clone(), labels.clone());
        setup_foreign_predicates(&mut vm);
        vm.step_limit = 5_000_000;
        vm.pc = *labels.get(&format!(\"{}/0\", key)).expect(\"unknown query\");
        println!(\"{}={}\", key, vm.run());
    }
}
").

:- dynamic xn_output/2.   % Machine, Lines

xn_build :-
    xn_dir(Dir),
    xn_clean,
    xn_preds(Ps),
    once(write_wam_rust_project(Ps, [module_name(uw_xn), no_kernels(true)], Dir)),
    atom_concat(Dir, '/src/main.rs', Main),
    xn_main(Src),
    setup_call_cleanup(open(Main, write, S), write(S, Src), close(S)),
    xn_process(cargo, [build, '--offline', '-q'], Dir, [], _, Err, Status),
    (   Status == exit(0)
    ->  true
    ;   throw(rust_build_failed(Status, Err))
    ).

xn_clean :-
    xn_dir(Dir),
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ).

xn_process(Exe, Args, Dir, Env, Out, Err, Status) :-
    tmp_file(xn_err, ErrFile),
    setup_call_cleanup(
        open(ErrFile, write, ES),
        ( process_create(path(Exe), Args,
                         [cwd(Dir), environment(Env), stdout(pipe(OS)),
                          stderr(stream(ES)), process(Pid)]),
          call_cleanup(read_string(OS, _, Out), close(OS)),
          process_wait(Pid, Status) ),
        close(ES)),
    read_file_to_string(ErrFile, Err, []),
    delete_file(ErrFile).

%% xn_answers(+Machine, -Lines): one line for each query.
xn_answers(Machine, Lines) :-
    xn_output(Machine, Lines), !.
xn_answers(Machine, Lines) :-
    xn_machine(Machine, Env),
    xn_dir(Dir),
    xn_queries(Qs),
    xn_process(cargo, [run, '--offline', '-q', '--bin', bench, '--'|Qs], Dir, Env, Out, Err, Status),
    (   Status == exit(0)
    ->  true
    ;   throw(rust_run_failed(Machine, Status, Err))
    ),
    split_string(Out, "\n", "\n", Lines),
    format(string(Engine), "engine=~w", [Machine]),
    (   Lines = [Engine|_] -> true ; throw(wrong_engine(Machine, Lines)) ),
    assertz(xn_output(Machine, Lines)).

xn_swi(Q, R) :- ( catch(user:Q, _, fail) -> R = true ; R = false ).

test_wam_rust_number_types :-
    run_tests(wam_rust_number_types).

% A build that fails is reported here and fails every test: an error of the setup
% itself would leave the exit status of run_tests at 0.
:- begin_tests(wam_rust_number_types,
               [ condition(cargo_available),
                 setup(( retractall(xn_output(_, _)), xn_install, catch(xn_build, E, print_message(error, E)) )),
                 cleanup(xn_clean) ]).

test(answers_as_swi, [forall(( xn_machine(Machine, _), xn_queries(Qs), member(Q, Qs) )),
                      true(Got == Expected)]) :-
    (   sub_atom(Q, 0, _, _, xn_all_) -> Swi = true ; xn_swi(Q, Swi) ),
    (   xn_own(Q) -> R = true ; xn_wrong(Q) -> ( Swi == true -> R = false ; R = true ) ; R = Swi ),
    format(string(Expected), "~w=~w", [Q, R]),
    xn_answers(Machine, Lines),
    format(string(Prefix), "~w=", [Q]),
    (   member(Got, Lines), string_concat(Prefix, _, Got) -> true ; Got = none ).

test(prints_a_float_as_a_float, [forall(xn_machine(Machine, _))]) :-
    xn_answers(Machine, Lines),
    assertion(memberchk("printed(3.0, 4)", Lines)),
    assertion(memberchk("formatted 3.0 4", Lines)),
    % SWI-Prolog writes g(h(3.0,4),[3.0]); the space is the runtime's.
    assertion(memberchk("g(h(3.0, 4), [3.0])", Lines)).

:- end_tests(wam_rust_number_types).
