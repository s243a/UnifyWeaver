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

:- discontiguous xn_clause/1, xn_wrong/1.

% ---------------------------------------------------------------------
% Every operator on every pair of numbers.
% ---------------------------------------------------------------------

xn_numbers([0, 1, 2, -1, -7, 3, 10, 9007199254740993, 9223372036854775807,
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
xn_op1(neg, -).
xn_op1(abs, abs).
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
    nth1(I, Ns, A), nth1(J, Ns, B),
    (   Op == (**) -> xn_small(Small), memberchk(A, Small), memberchk(B, Small) ; true ),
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
    nth1(I, Ns, A), nth1(J, Ns, B),
    G =.. [Op, A, B],
    ( call(G) -> R = yes ; R = no ).

% A negative float to a broken power is NaN here, an error in SWI-Prolog (its
% flag float_undefined); and this division crashes SWI-Prolog 9.0.
xn_differs(**, A, B) :- A < 0, float(B), B =\= truncate(B).
xn_differs(/, -9223372036854775808, -1).

% With a float operand a power is a float here. SWI-Prolog 9.0 gives an integer
% for some of these, such as 1 for 2.5 ** 0.0 and for 1 ** 2.5.
xn_float_power(**, A, B, R) :- integer(R), ( float(A) -> true ; float(B) ).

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
xn_clause((Bad :- xn_want(Name, I, J, W), xn_num(I, A), xn_num(J, B), Goal, R \== W)) :-
    xn_name(Name),
    atom_concat(xn_bad_, Name, Bad),
    atom_concat(xn_do_, Name, Do),
    Goal =.. [Do, A, B, R].
xn_clause((All :- \+ Bad)) :-
    xn_name(Name),
    atom_concat(xn_bad_, Name, Bad),
    atom_concat(xn_all_, Name, All).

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
    (   xn_wrong(Q) -> ( Swi == true -> R = false ; R = true ) ; R = Swi ),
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
