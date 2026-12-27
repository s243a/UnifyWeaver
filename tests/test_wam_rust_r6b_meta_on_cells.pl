:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
%
% test_wam_rust_r6b_meta_on_cells.pl
%
% R6b (D157): the heap-cell machine stops sending user code and its
% execution state to the `Value` coprocessor: dynamic-predicate calls and
% meta-calls of program predicates are no longer bridged, current_predicate/1
% and clause/2's errors run on cells, the unknown-procedure policy builds its
% ball on cells, and findall/3 and aggregate_all/3 called as goals (meta-called,
% or in a goal position the compiler does not inline) run their goal on cells.
% findall/4, forall/2, bagof/3 and setof/3 on that route, which the Value
% runtime does not implement (existence_error), follow SWI-Prolog on cells.
% See docs/reports/wam_rust_r6b_meta_dynamic_on_cells.md.
%
% Every program is compiled through write_wam_rust_project/3 and its 0-arity
% driver r6_<Name>/0 is run by its WAM label on both machines: `value` (the
% Value machine, WamState) and `cells` (UW_WAM_CELLS=1: WamState::run
% delegates to the heap-cell machine, CellWam). The driver checks the
% runtime's own `engine=` line, as tests/test_wam_rust_unknown_procedure.pl
% does. stdout, success and the uncaught ball are compared with SWI-Prolog
% running the SAME clauses in this process:
%
%   * r6_expect(Name, all3): SWI, Value and cells give the same answers;
%   * r6_expect(Name, value_differs(Out, Outcome)): cells give SWI's answers;
%     the Value machine has no implementation of the goal on that route and
%     gives Out/Outcome (pinned here, so a change is seen); R6b does not
%     change the Value machine;
%   * r6_expect(Name, machines): not oracled by SWI (variable names, a
%     caller context SWI names differently); both machines agree;
%   * r6_expect(Name, pinned(Out, Outcome, VOut, VOutcome)): cells give
%     Out/Outcome, written here (an answer of SWI-Prolog 9.1.4 or later that
%     an older installed SWI gives differently); the Value machine gives
%     VOut/VOutcome.
%
% With UW_WAM_CELLS_STATS=1 the cell run reports its bridged calls by name;
% none of the ported operations, and no program predicate, may be among them.
%
%   swipl -g "run_tests,halt" -t "halt(1)" tests/test_wam_rust_r6b_meta_on_cells.pl

:- module(test_wam_rust_r6b_meta_on_cells, [test_wam_rust_r6b_meta_on_cells/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(filesex), [make_directory_path/1,
                                 delete_directory_and_contents/1]).
:- use_module(library(process)).
:- use_module(library(readutil)).
:- use_module('../src/unifyweaver/targets/wam_rust_target',
              [write_wam_rust_project/3]).

% ---------------------------------------------------------------------
% Static helper predicates (compiled with the programs).
% ---------------------------------------------------------------------

r6_fact(r6p(a, 1)).
r6_fact(r6p(a, 2)).
r6_fact(r6p(b, 3)).
r6_fact(r6q(b, 2)).
r6_fact(r6q(a, 3)).
r6_fact(r6q(b, 1)).
r6_fact(r6q(a, 3)).
r6_fact(r6r(x, 1, u)).
r6_fact(r6r(y, 2, u)).
r6_fact(r6r(x, 3, v)).
r6_fact(r6s(3)).
r6_fact(r6w(f(_, a), 1)).
r6_fact(r6w(f(_, b), 2)).
r6_fact(r6w(f(_, a), 3)).
r6_fact((r6dbl(X, Y) :- Y is X * 2)).
r6_fact((r6pos(X) :- X > 0)).

% ---------------------------------------------------------------------
% Programs. r6_clause(Name, Clause): the driver r6_<Name>/0 is the first
% clause head.
% ---------------------------------------------------------------------

:- discontiguous r6_clause/2, r6_expect/2.

% --- part 1: dynamic predicates -------------------------------------

% facts and a rule over a compiled predicate, all solutions
r6_clause(dyn_basic,
          (r6_dyn_basic :-
               assertz(r6d(1)), assertz(r6d(2)), assertz((r6d(X) :- r6s(X))),
               findall(X, r6d(X), L), write(L), nl)).
r6_expect(dyn_basic, all3).
% a cut in a rule body prunes the later clauses of the predicate
r6_clause(dyn_cut,
          (r6_dyn_cut :-
               assertz((r6dc(X) :- member(X, [1, 2, 3]), X >= 2, !)),
               assertz(r6dc(9)),
               findall(X, r6dc(X), L), write(L), nl)).
r6_expect(dyn_cut, all3).
% call/1 in a rule body is opaque to cut
r6_clause(dyn_cut_call,
          (r6_dyn_cut_call :-
               assertz((r6do(X) :- call((member(X, [1, 2, 3]), !)))),
               assertz(r6do(9)),
               findall(X, r6do(X), L), write(L), nl)).
r6_expect(dyn_cut_call, all3).
% bindings made by a dynamic clause reach the caller
r6_clause(dyn_bind,
          (r6_dyn_bind :-
               assertz(r6db(f(X, Y), X, Y)),
               r6db(T, 1, B), B = z, write(T), nl)).
r6_expect(dyn_bind, all3).
% an exception thrown by a rule body is caught by the caller's catch/3
r6_clause(dyn_throw,
          (r6_dyn_throw :-
               assertz((r6dt(X) :- X > 0, throw(oops(X)))),
               catch(r6dt(1), oops(V), true), write(V), nl)).
r6_expect(dyn_throw, all3).
% ... also when the throwing clause is reached on a redo
r6_clause(dyn_throw_redo,
          (r6_dyn_throw_redo :-
               assertz(r6dr(1)), assertz((r6dr(X) :- throw(redo_ball(X)))),
               catch(r6_dtr_c, redo_ball(Z),
                     ( var(Z) -> write(unbound) ; write(Z) )),
               nl)).
r6_clause(dyn_throw_redo, (r6_dtr_c :- r6dr(Y), Y > 1)).
r6_expect(dyn_throw_redo, all3).
% a dynamic predicate meta-called (call/N), with extra arguments
r6_clause(dyn_meta,
          (r6_dyn_meta :-
               assertz((r6dm(X, Y) :- Y is X + 10)),
               G = r6dm(1), call(G, A), maplist(r6dm, [2, 3], Bs),
               write([A, Bs]), nl)).
r6_expect(dyn_meta, all3).
% a dynamic predicate as the goal of a meta-called findall
r6_clause(dyn_in_meta_findall,
          (r6_dyn_in_meta_findall :-
               assertz(r6dq(1)), assertz((r6dq(X) :- member(X, [2, 3]))),
               G = findall(X, r6dq(X), L), call(G), write(L), nl)).
r6_expect(dyn_in_meta_findall, all3).
% an unknown procedure in a rule body, caught (existence_error)
r6_clause(dyn_unknown,
          (r6_dyn_unknown :-
               assertz((r6du(X) :- r6_nodef_a(X))),
               catch(r6du(1), error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
r6_expect(dyn_unknown, all3).
% an unknown procedure meta-called by include/3 and maplist/2, caught: the
% ball's variables must not alias a stale heap cell when catch/3 imports it
% (the run's registers are copied out afterwards)
r6_clause(unknown_meta_list,
          (r6_unknown_meta_list :-
               catch(( include(r6_nodef_x, [1, 2], L), write(L) ),
                     error(existence_error(procedure, N/A), _), write(caught(N, A))),
               catch(maplist(r6_nodef_y, [1, 2]),
                     error(existence_error(procedure, M/B), _), write(caught(M, B))),
               nl)).
r6_expect(unknown_meta_list, all3).
% the unknown-procedure policy in a rule body (also run under
% UW_WAM_UNKNOWN=warning and =fail, below)
r6_clause(dyn_unknown_policy,
          (r6_dyn_unknown_policy :-
               assertz((r6dw(X) :- r6_nodef_w(X))),
               write(start), nl,
               ( r6dw(1) -> write(yes) ; write(no) ), nl)).
r6_expect(dyn_unknown_policy, all3).
% current_predicate/1 enumerating the arities of a dynamic predicate
r6_clause(dyn_current_predicate,
          (r6_dyn_current_predicate :-
               assertz(r6cp(1)), assertz(r6cp(1, 2)),
               findall(A, current_predicate(r6cp/A), L0), msort(L0, L),
               ( current_predicate(r6cp/3) -> write(yes) ; write(no) ),
               ( current_predicate(r6cp/2) -> write(yes) ; write(no) ),
               write(L), nl)).
r6_expect(dyn_current_predicate, all3).
% clause/2 errors
r6_clause(dyn_clause_errors,
          (r6_dyn_clause_errors :-
               catch(clause(_, _), error(E1, _), true),
               catch(clause(7, _), error(E2, _), true),
               write([E1, E2]), nl)).
r6_expect(dyn_clause_errors, all3).

% --- part 2: aggregates on the builtin route (meta-called, or in an inner
% goal position the compiler does not inline) --------------------------

r6_clause(meta_findall,
          (r6_meta_findall :-
               G = findall(X, member(X, [c, a, b]), L), call(G), write(L), nl)).
r6_expect(meta_findall, all3).
r6_clause(meta_findall_disj,
          (r6_meta_findall_disj :-
               G = findall(p(X, Y), ( member(X, [1, 2]), ( Y = a ; Y = b ) ), L),
               call(G), write(L), nl)).
r6_expect(meta_findall_disj, all3).
r6_clause(meta_findall_cut,
          (r6_meta_findall_cut :-
               G = findall(X, ( member(X, [1, 2, 3]), ! ), L), call(G),
               C = !, H = findall(X, ( member(X, [1, 2]), call(C) ), M), call(H),
               write([L, M]), nl)).
r6_expect(meta_findall_cut, all3).
r6_clause(meta_findall_throw,
          (r6_meta_findall_throw :-
               G = findall(X, ( member(X, [1, 2]), X > 1, throw(e(X)) ), _),
               catch(call(G), e(V), true), write(V), nl)).
r6_expect(meta_findall_throw, all3).
r6_clause(meta_findall_unbound,
          (r6_meta_findall_unbound :-
               G = findall(X, member(p(X, Y), [p(1, a), p(2, b)]), L), call(G),
               ( var(Y) -> write(unbound) ; write(Y) ), write(L), nl)).
r6_expect(meta_findall_unbound, all3).
r6_clause(meta_findall_nested,
          (r6_meta_findall_nested :-
               G = findall(p(N, L), ( member(N, [1, 2]),
                                  findall(X, ( member(X, [a, b, c]), r6s(N0), N0 > N ), L) ), R),
               call(G), write(R), nl)).
r6_expect(meta_findall_nested, all3).
r6_clause(meta_findall_unknown,
          (r6_meta_findall_unknown :-
               G = findall(X, r6_nodef_b(X), L),
               catch(call(G), error(existence_error(procedure, N/A), _),
                     L = caught(N, A)),
               write(L), nl)).
r6_expect(meta_findall_unknown, all3).
r6_clause(findall4,
          (r6_findall4 :-
               findall(X, member(X, [1, 2]), L, [t]),
               findall(X, member(X, []), M, T), T = [end],
               write([L, M]), nl)).
r6_expect(findall4, value_differs('', error(existence_error(procedure, findall/4)))).
r6_clause(meta_findall4,
          (r6_meta_findall4 :-
               G = findall(X, member(X, [1, 2]), L, T), call(G), T = [z],
               write(L), nl)).
r6_expect(meta_findall4, value_differs('', error(existence_error(procedure, findall/4)))).
r6_clause(agg_inner,
          (r6_agg_inner :-
               findall(p(K, C), ( member(K, [a, b, c]), aggregate_all(count, r6p(K, _), C) ), L),
               write(L), nl)).
r6_expect(agg_inner, all3).
% the compiler leaves these to the builtins: a cut, a goal that is a variable,
% max(X, W); in the clause body, as its last goal, and in a branch
r6_clause(agg_not_in_line,
          (r6_agg_not_in_line :-
               aggregate_all(count, ( member(_, [a, b, c]), ! ), C1),
               G = member(X, [4, 9, 2]),
               aggregate_all(sum(X), G, S),
               aggregate_all(max(Y, W), member(p(Y, W), [p(1, a), p(3, b), p(2, c)]), M),
               findall(X, G, L),
               ( aggregate_all(min(Y, W), member(p(Y, W), [p(1, a), p(3, b)]), N) -> true ; N = none ),
               write([C1, S, M, L, N]), nl,
               r6_agg_last(G, X))).
r6_clause(agg_not_in_line,
          (r6_agg_last(G, X) :-
               aggregate_all(bag(X), G, B), write(B), nl, aggregate_all(count, G, 3))).
r6_expect(agg_not_in_line, all3).
% bagof/3 around an aggregate with an expression groups by K only
r6_clause(bagof_sum,
          (r6_bagof_sum :-
               F = 2,
               findall(p(K, L), bagof(s(X, S), ( r6q(K, X), aggregate_all(sum(Y * F), member(Y, [1, X]), S) ), L), R),
               write(R), nl)).
r6_expect(bagof_sum, value_differs('', error(existence_error(procedure, bagof/3)))).
% and by the result of a findall/3 or count
r6_clause(bagof_result,
          (r6_bagof_result :-
               findall(p(K, L), bagof(X, ( member(X, [a, b, c]), findall(Y, member(X-Y, [a-2, b-1, c-2]), K) ), L), R),
               findall(p(K, L), setof(X, ( member(X, [a, b, c]), aggregate_all(count, member(X, [a, b, a]), K) ), L), S),
               write([R, S]), nl)).
r6_expect(bagof_result, value_differs('', error(existence_error(procedure, bagof/3)))).
r6_clause(meta_aggregate_all,
          (r6_meta_aggregate_all :-
               G1 = aggregate_all(sum(X), member(X, [1, 2, 3]), S), call(G1),
               G2 = aggregate_all(max(X), member(X, [4, 9, 2]), Mx), call(G2),
               G3 = aggregate_all(min(X), member(X, [4, 9, 2]), Mn), call(G3),
               G4 = aggregate_all(bag(X), member(X, [c, a, c]), B), call(G4),
               G5 = aggregate_all(set(X), member(X, [c, a, c]), St), call(G5),
               G6 = aggregate_all(count, member(_, [x, y]), C), call(G6),
               G7 = aggregate_all(max(X, W), member(p(X, W), [p(1, a), p(3, b), p(2, c)]), MW), call(G7),
               G8 = aggregate_all(sum(X * 2), member(X, [1, 2]), S2), call(G8),
               write([S, Mx, Mn, B, St, C, MW, S2]), nl)).
r6_expect(meta_aggregate_all, all3).
r6_clause(meta_aggregate_all_empty,
          (r6_meta_aggregate_all_empty :-
               G1 = aggregate_all(count, fail, C), call(G1),
               G2 = aggregate_all(sum(X), member(X, []), S), call(G2),
               G3 = aggregate_all(bag(X), member(X, []), B), call(G3),
               G4 = aggregate_all(max(X), member(X, []), _),
               ( call(G4) -> M = some ; M = none ),
               write([C, S, B, M]), nl)).
r6_expect(meta_aggregate_all_empty, all3).
r6_clause(bagof_group,
          (r6_bagof_group :-
               findall(p(K, L), bagof(X, r6q(K, X), L), R), write(R), nl)).
r6_expect(bagof_group, value_differs('', error(existence_error(procedure, bagof/3)))).
r6_clause(setof_group,
          (r6_setof_group :-
               findall(p(K, L), setof(X, r6q(K, X), L), R), write(R), nl)).
r6_expect(setof_group, value_differs('', error(existence_error(procedure, setof/3)))).
r6_clause(bagof_caret,
          (r6_bagof_caret :-
               findall(L, bagof(X, K^r6q(K, X), L), R),
               findall(L2, setof(X2, K2^r6q(K2, X2), L2), S),
               write([R, S]), nl)).
% no free variables, so in line in the findall/3 goal (D164): both engines
r6_expect(bagof_caret, all3).
r6_clause(bagof_two_witnesses,
          (r6_bagof_two_witnesses :-
               findall(p(K, T, L), bagof(N, r6r(K, N, T), L), R), write(R), nl)).
r6_expect(bagof_two_witnesses, value_differs('', error(existence_error(procedure, bagof/3)))).
r6_clause(meta_bagof,
          (r6_meta_bagof :-
               G = bagof(X, r6p(K, X), L), call(G), write([K, L]), nl)).
r6_expect(meta_bagof, value_differs('', error(existence_error(procedure, bagof/3)))).
r6_clause(meta_setof_sort,
          (r6_meta_setof_sort :-
               G = setof(p(X, Y), member(p(X, Y), [p(b, 1), p(a, 2), p(b, 1), p(a, 1)]), L), call(G),
               write(L), nl)).
r6_expect(meta_setof_sort, value_differs('', error(existence_error(procedure, setof/3)))).
% setof keeps two integers that differ beyond float precision (2^53, 2^53+1):
% standard order compares integers exactly, so neither is a duplicate
r6_clause(meta_setof_bigint,
          (r6_meta_setof_bigint :-
               G = setof(X, member(X, [9007199254740993, 9007199254740992, 9007199254740993]), L),
               call(G), write(L), nl)).
r6_expect(meta_setof_bigint, value_differs('', error(existence_error(procedure, setof/3)))).
% an integer against a float, exactly (SWI-Prolog 9.1.4 on: cmpr/2's order,
% the float first on a tie): -2^53-1 < -2^53.0 < -2^53; SWI 9.0.4 compares
% mixed pairs as floats and puts the float first. Floats print as `float`.
r6_clause(meta_setof_mixed,
          (r6_meta_setof_mixed :-
               G = setof(X, member(X, [-9007199254740992.0, -9007199254740993, -9007199254740992]), L),
               call(G),
               findall(T, ( member(Y, L), ( integer(Y) -> T = Y ; T = float ) ), Ts),
               write(Ts), nl)).
r6_expect(meta_setof_mixed,
          pinned('[-9007199254740993,float,-9007199254740992]', true,
                 '', error(existence_error(procedure, setof/3)))).
% small mixed numbers (the same order in every SWI version); the floats are
% named (f_neg1, f_1, f_1_5), as write/1's float text is not compared here
r6_clause(meta_setof_mixed_small,
          (r6_meta_setof_mixed_small :-
               G = setof(X, member(X, [2, 1.5, 1, 1.0, -1, -1.0, 1]), L),
               call(G),
               findall(T, ( member(Y, L), ( integer(Y) -> T = Y ; Y < 0 -> T = f_neg1 ; Y < 1.2 -> T = f_1 ; T = f_1_5 ) ), Ts),
               write(Ts), nl)).
r6_expect(meta_setof_mixed_small, value_differs('', error(existence_error(procedure, setof/3)))).
% NaN, signed zero and infinity in setof/3 (SWI-Prolog's standard order: NaN
% before every number and all NaNs equal, -inf, -0.0 before 0.0, a float
% before the integer it ties with): six distinct answers, the integer 0 the
% fifth. Floats print as f (write/1's float text is not compared here).
r6_clause(meta_setof_nan_zero,
          (r6_meta_setof_nan_zero :-
               N is nan, I is -inf,
               G = setof(X, member(X, [1.0, N, 0.0, -0.0, 0, N, I, 0.0]), L),
               call(G),
               findall(T, ( member(Y, L), ( integer(Y) -> T = Y ; T = f ) ), Ts),
               write(Ts), nl)).
r6_expect(meta_setof_nan_zero, value_differs('', error(existence_error(procedure, setof/3)))).
% bagof/3 grouped by a NaN, -0.0 or 0.0 witness: the NaN answers are one
% group, -0.0 and 0.0 are two (SWI's =@=), in that order
r6_clause(bagof_nan_zero_witness,
          (r6_bagof_nan_zero_witness :-
               N is nan,
               findall(L, bagof(V, member(K-V, [N-1, 0.0-2, (-0.0)-3, N-4]), L), Ls),
               write(Ls), nl)).
r6_expect(bagof_nan_zero_witness, value_differs('', error(existence_error(procedure, bagof/3)))).
% a proper list against another compound of arity 2: ordered by functor name
% ('[|]'), never equal, so setof/3 keeps both and bagof/3 does not split the
% [a] group around h(b,1)
r6_clause(meta_setof_list_compound,
          (r6_meta_setof_list_compound :-
               G = setof(X, member(X, [h(b,1), [a], h(a,2), 'Z'(a,1), [a,b], z(a,1), [a]]), L),
               call(G),
               write(L), nl)).
r6_expect(meta_setof_list_compound, value_differs('', error(existence_error(procedure, setof/3)))).
r6_clause(bagof_list_compound_witness,
          (r6_bagof_list_compound_witness :-
               findall(L, bagof(V, member(K-V, [[b]-1, h(b,1)-2, [a]-3, [b]-4, h(b,1)-5]), L), Ls),
               write(Ls), nl)).
r6_expect(bagof_list_compound_witness, value_differs('', error(existence_error(procedure, bagof/3)))).
% the same list built by a clause body, =.., functor/3, copy_term/2 and a
% bound tail is one answer; nested and partial lists keep their place
r6_clause(meta_setof_list_built,
          (r6_meta_setof_list_built :-
               A =.. ['[|]', a, [b]],
               functor(F, '[|]', 2), F =.. [_, a, [b]],
               copy_term([a,b], C), D = [a|T], T = [b],
               G = setof(X, member(X, [h(a,[b]), A, F, C, D, [[a]], [h(a,1)], [a|b], [[a],b], h([a],[])]), L),
               call(G),
               findall(Y, ( member(Z, L), ( Z == [a|b] -> Y = partial ; Y = Z ) ), Ys),
               write(Ys), nl)).
r6_expect(meta_setof_list_built, value_differs('', error(existence_error(procedure, setof/3)))).
% [] comes before every other atom, also those with an earlier text, in
% setof/3 and in bagof/3's group order
r6_clause(setof_bagof_empty_list_order,
          (r6_setof_bagof_empty_list_order :-
               G = setof(X, member(X, [a, 'Z', [], '!', 3, [a]]), L),
               call(G), write(L), nl,
               findall(K-Vs, bagof(V, member(K-V, ['Z'-1, []-2, a-3, 'Z'-4, []-5]), Vs), KVs),
               findall(Vs1, member(_-Vs1, KVs), Ls),
               write(Ls), nl)).
r6_expect(setof_bagof_empty_list_order, value_differs('', error(existence_error(procedure, setof/3)))).
% bagof with a free witness whose keys hold fresh variables, in proof order
% f(_,a), f(_,b), f(_,a): the two f(_,a) keys are variants, so they are one
% group (a: [1,3]; b: [2]), as SWI-Prolog's bind_bagof_keys makes them; the
% groups are sorted here so that only their contents are compared. (bagof is
% called directly in the findall goal, the builtin route: a meta-called
% call(G) inside a findall goal is first-solution on both machines today.)
r6_clause(bagof_var_witness,
          (r6_bagof_var_witness :-
               findall([A, L], ( bagof(V, r6w(K, V), L), K = f(_, A) ), R0),
               msort(R0, R), write(R), nl)).
r6_expect(bagof_var_witness, value_differs('', error(existence_error(procedure, bagof/3)))).
r6_clause(bagof_empty,
          (r6_bagof_empty :-
               G = bagof(X, member(X, []), L),
               ( call(G) -> write(L) ; write(empty) ),
               H = setof(X, fail, M),
               ( call(H) -> write(M) ; write(empty) ),
               nl)).
r6_expect(bagof_empty, value_differs('', error(existence_error(procedure, bagof/3)))).
% bagof/3 and setof/3 in a disjunction of a clause, backtracked into for
% every group (the compiler inlines a clause-body bagof only without a
% witness), the clause's caller backtracking into it
r6_clause(bagof_disj,
          (r6_bagof_disj :-
               findall(p(K, L), r6_bgd(K, L), R), findall(p(K2, L2), r6_sgd(K2, L2), S),
               write([R, S]), nl)).
r6_clause(bagof_disj, (r6_bgd(K, L) :- ( bagof(X, r6q(K, X), L) ; K = none, L = [] ))).
r6_clause(bagof_disj, (r6_sgd(K, L) :- ( setof(X, r6q(K, X), L) ; K = none, L = [] ), true)).
r6_expect(bagof_disj, value_differs('', error(existence_error(procedure, bagof/3)))).
% a cut after a grouped bagof commits to the first group; a dynamic goal
r6_clause(bagof_cut_dyn,
          (r6_bagof_cut_dyn :-
               assertz(r6dg(b, 1)), assertz(r6dg(a, 2)), assertz(r6dg(b, 3)),
               findall(p(K, L), ( bagof(X, r6dg(K, X), L), ! ), R),
               findall(p(K2, L2), bagof(X2, r6dg(K2, X2), L2), S),
               write([R, S]), nl)).
r6_expect(bagof_cut_dyn, value_differs('', error(existence_error(procedure, bagof/3)))).
% a ball thrown inside a bagof goal reaches catch/3
r6_clause(bagof_throw,
          (r6_bagof_throw :-
               catch(findall(L, bagof(X, ( member(X, [1, 2]), X > 1, throw(bt(X)) ), L), _), bt(V), true),
               write(V), nl)).
r6_expect(bagof_throw, value_differs('', error(existence_error(procedure, bagof/3)))).
% variant witnesses are one group; ^ over a compound
r6_clause(bagof_variant,
          (r6_bagof_variant :-
               findall(L, bagof(X, member(X-_, [1-a, 2-b]), L), R),
               findall(L2, bagof(X2, f(Y, Z)^member(p(X2, Y, Z), [p(1, a, b), p(2, c, d)]), L2), S),
               write([R, S]), nl)).
r6_expect(bagof_variant, value_differs('', error(existence_error(procedure, bagof/3)))).
r6_clause(meta_forall,
          (r6_meta_forall :-
               G = forall(member(X, [1, 2]), X > 0),
               ( call(G) -> write(yes) ; write(no) ),
               H = forall(member(X, [1, -2]), r6pos(X)),
               ( call(H) -> write(yes) ; write(no) ),
               nl)).
r6_expect(meta_forall, value_differs('', error(existence_error(procedure, forall/2)))).
% forall/2 stops at the first counterexample (side effects show it)
r6_clause(meta_forall_stop,
          (r6_meta_forall_stop :-
               G = forall(member(X, [1, 2, 3]), ( write(X), X < 2 )),
               ( call(G) -> write(yes) ; write(no) ), nl)).
r6_expect(meta_forall_stop, value_differs('', error(existence_error(procedure, forall/2)))).
r6_clause(meta_forall_throw,
          (r6_meta_forall_throw :-
               G = forall(member(X, [1, 2]), ( X > 1 -> throw(f(X)) ; true )),
               catch(call(G), f(V), true), write(V), nl)).
r6_expect(meta_forall_throw, value_differs('', error(existence_error(procedure, forall/2)))).

% --- not oracled by SWI: both machines agree ---------------------------

% answer variables of a meta-called findall (their names are printed)
r6_clause(meta_findall_vars,
          (r6_meta_findall_vars :-
               G = findall(f(X, Y, X), member(Y, [a, b]), L), call(G),
               write(L), nl)).
r6_expect(meta_findall_vars, machines).
% the name counter after a meta-called findall whose goal makes fresh
% variables (functor/3), with a fresh variable made after it
r6_clause(meta_findall_counter,
          (r6_meta_findall_counter :-
               G = findall(p(X, Y), ( member(X, [1, 2]), functor(Y, g, 1) ), L), call(G),
               functor(T, h, 2), write([L, T]), nl)).
r6_expect(meta_findall_counter, machines).
% ... a goal running dynamic rules (their clauses renamed) and nested
% findalls, and an aggregate_all(bag) with variables
r6_clause(meta_agg_counter,
          (r6_meta_agg_counter :-
               assertz((r6dv(f(X, Z)) :- member(X, [a, b]), functor(Z, k, 1))),
               G = findall(q(V, W), ( r6dv(V), findall(U, member(U, [W, _]), _) ), L), call(G),
               H = aggregate_all(bag(f(A, _)), member(A, [1, 2]), B), call(H),
               functor(T, h, 1), write([L, B, T]), nl)).
r6_expect(meta_agg_counter, machines).
% a ball with variables thrown out of a meta-called findall
r6_clause(meta_findall_ball_vars,
          (r6_meta_findall_ball_vars :-
               G = findall(X, ( member(X, [1, 2]), X > 1, throw(b(X, _, f(_))) ), _),
               catch(call(G), B, true), functor(T, h, 1), write([B, T]), nl)).
r6_expect(meta_findall_ball_vars, machines).
% an unknown procedure in a findall goal meta-called from a dynamic rule body
r6_clause(ctx_meta_findall_dyn,
          (r6_ctx_meta_findall_dyn :-
               assertz((r6dk :- G = findall(X, r6_nodef_k(X), _), call(G))),
               catch(r6dk_caller, error(existence_error(procedure, P), context(C, _)),
                     ( C = CN/CA -> write(ctx(P, CN, CA)) ; write(ctx_other(P)) )),
               nl)).
r6_clause(ctx_meta_findall_dyn, (r6dk_caller :- r6dk, true)).
r6_expect(ctx_meta_findall_dyn, machines).
% the caller context of an unknown procedure inside a meta-called findall
r6_clause(ctx_meta_findall,
          (r6_ctx_meta_findall :-
               catch(r6_ctx_mf_inner, error(existence_error(procedure, _), context(C, _)),
                     ( C = CN/CA -> write(ctx(CN, CA)) ; write(ctx_other) )),
               nl)).
r6_clause(ctx_meta_findall,
          (r6_ctx_mf_inner :- G = findall(X, r6_nodef_c(X), _), call(G), true)).
r6_expect(ctx_meta_findall, machines).

% current_predicate/1's errors: SWI succeeds for an unbound spec and reports
% a malformed name or arity as type_error(predicate_indicator, _)
r6_clause(dyn_current_predicate_errors,
          (r6_dyn_current_predicate_errors :-
               catch(current_predicate(_), error(E1, _), true),
               catch(current_predicate(foo), error(E2, _), true),
               catch(current_predicate(7/1), error(E3, _), true),
               catch(current_predicate(r6cp/x), error(E4, _), true),
               write([E1, E2, E3, E4]), nl)).
r6_expect(dyn_current_predicate_errors, machines).

%% r6_runtime_dynamic(?PI)
%  Created by the drivers at run time; abolished before generation so the
%  generator does not see them as declared dynamic.
r6_runtime_dynamic(r6d/1).
r6_runtime_dynamic(r6dc/1).
r6_runtime_dynamic(r6do/1).
r6_runtime_dynamic(r6db/3).
r6_runtime_dynamic(r6dt/1).
r6_runtime_dynamic(r6dr/1).
r6_runtime_dynamic(r6dm/2).
r6_runtime_dynamic(r6dq/1).
r6_runtime_dynamic(r6du/1).
r6_runtime_dynamic(r6dw/1).
r6_runtime_dynamic(r6dv/1).
r6_runtime_dynamic(r6dk/0).
r6_runtime_dynamic(r6dg/2).
r6_runtime_dynamic(r6cp/1).
r6_runtime_dynamic(r6cp/2).

r6_programs(Names) :-
    findall(N, r6_clause(N, _), Ns0),
    sort(Ns0, Names).

r6_driver(Name, D) :-
    once(r6_clause(Name, C)),
    C = (H :- _),
    functor(H, D, 0).

% ---------------------------------------------------------------------
% Installation
% ---------------------------------------------------------------------

r6_clause_pi(C, F/A) :-
    ( C = (H :- _) -> true ; H = C ),
    functor(H, F, A).

r6_all_clauses(Cs) :-
    findall(C, r6_clause(_, C), Cs1),
    findall(C, r6_fact(C), Cs2),
    append(Cs2, Cs1, Cs).

r6_program_pis(PIs) :-
    r6_all_clauses(Cs),
    findall(PI, ( member(C, Cs), r6_clause_pi(C, PI) ), PIs0),
    sort(PIs0, PIs).

install_r6_programs :-
    r6_program_pis(PIs),
    forall(member(F/A, PIs),
           ( functor(H, F, A), catch(retractall(user:H), _, true) )),
    forall(r6_runtime_dynamic(F/A),
           catch(abolish(user:F/A), _, true)),
    r6_all_clauses(Cs),
    forall(member(C, Cs), assertz(user:C)).

r6_rust_preds(Preds) :-
    r6_program_pis(PIs),
    findall(user:PI, member(PI, PIs), Preds).

% ---------------------------------------------------------------------
% SWI oracle
% ---------------------------------------------------------------------

%% swi_run(+Name, -Out, -Outcome)
%  Outcome: true | false | error(Formal).
swi_run(Name, Out, Outcome) :-
    forall(r6_runtime_dynamic(F/A),
           ( functor(H, F, A), catch(retractall(user:H), _, true) )),
    r6_driver(Name, D),
    with_output_to(string(Raw),
                   catch(( user:D -> R = true ; R = false ), E, R = error(E))),
    (   R = error(error(Formal, _)) -> Outcome = error(Formal)
    ;   R = error(Other) -> Outcome = error(Other)
    ;   Outcome = R
    ),
    normalize_output(Raw, Out).

normalize_output(Raw, Out) :-
    split_string(Raw, "\n", "\r", Lines0),
    exclude(==(""), Lines0, Lines),
    atomic_list_concat(Lines, "\n", Joined),
    split_string(Joined, " \t", "", Parts),
    atomic_list_concat(Parts, '', Out).

% ---------------------------------------------------------------------
% Rust builds
% ---------------------------------------------------------------------

cargo_available :-
    catch(
        ( process_create(path(cargo), ['--version'],
                         [stdout(null), stderr(null), process(Pid)]),
          process_wait(Pid, exit(0)) ),
        _, fail).

%% r6_mode(?Mode, ?EmitOpts, ?Dir)
r6_mode(interpreter, [emit_mode(interpreter)], 'output/rust_wam_r6b_interpreter').
r6_mode(functions, [emit_mode(functions)], 'output/rust_wam_r6b_functions').

:- dynamic r6_built/1.

r6_ensure_built(Mode) :-
    (   r6_built(Mode)
    ->  true
    ;   r6_mode(Mode, EmitOpts, Dir),
        ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ),
        make_directory_path(Dir),
        install_r6_programs,
        r6_rust_preds(Preds),
        append([module_name('r6probe'), wam_fallback(true)], EmitOpts, Opts),
        with_output_to(string(_), write_wam_rust_project(Preds, Opts, Dir)),
        write_r6_driver(Dir),
        format(atom(Cmd), 'cd ~w && cargo build --bin r6_probe 2>&1', [Dir]),
        process_create(path(sh), ['-c', Cmd],
                       [stdout(pipe(Out)), stderr(std), process(Pid)]),
        read_string(Out, _, OutStr), close(Out),
        process_wait(Pid, Status),
        (   Status == exit(0)
        ->  assertz(r6_built(Mode))
        ;   format(user_error, "~n[cargo build output, ~w]~n~w~n", [Mode, OutStr]),
            throw(r6_build_failed(Mode, Status))
        )
    ).

r6_bin(Mode, Bin) :-
    r6_mode(Mode, _, Dir),
    format(atom(Bin), '~w/target/debug/r6_probe', [Dir]).

write_r6_driver(Dir) :-
    atomic_list_concat([Dir, '/src/bin/r6_probe'], BinDir),
    make_directory_path(BinDir),
    atomic_list_concat([BinDir, '/main.rs'], Path),
    r6_driver_source(Src),
    setup_call_cleanup(open(Path, write, S), write(S, Src), close(S)).

%  The driver of tests/test_wam_rust_unknown_procedure.pl: it prints the
%  engine, the uncaught ball, if any, as Prolog text (atoms quoted, functors
%  without their arity suffix) and the run's result, on stderr.
r6_driver_source(
"// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (s243a)
//
// r6_probe: run a 0-arity driver predicate by its WAM label; report the
// engine, success and any uncaught ball on stderr.
#![allow(unused_imports, dead_code)]
use r6probe::state::WamState;
use r6probe::value::Value;
use r6probe::{setup_foreign_predicates, shared_wam_program};

fn quote(s: &str) -> String {
    let mut o = String::from(\"'\");
    for c in s.chars() {
        match c {
            '\\'' => o.push_str(\"\\\\'\"),
            '\\\\' => o.push_str(\"\\\\\\\\\"),
            _ => o.push(c),
        }
    }
    o.push('\\'');
    o
}

fn functor_name(f: &str, arity: usize) -> String {
    if let Some((base, ar)) = f.rsplit_once('/') {
        if ar.parse::<usize>().ok() == Some(arity) { return base.to_string(); }
    }
    f.to_string()
}

fn render(vm: &WamState, v: &Value) -> String {
    let v = vm.deref_heap(&vm.deref_var(v));
    match &v {
        Value::Atom(s) => quote(&s.to_string()),
        Value::Integer(n) => n.to_string(),
        Value::Float(f) => format!(\"{:?}\", f),
        Value::Str(f, args) => {
            let parts: Vec<String> = args.iter().map(|a| render(vm, a)).collect();
            format!(\"{}({})\", quote(&functor_name(&f.to_string(), args.len())), parts.join(\",\"))
        }
        Value::List(items) => {
            let parts: Vec<String> = items.iter().map(|a| render(vm, a)).collect();
            format!(\"[{}]\", parts.join(\",\"))
        }
        _ => \"_\".to_string(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (code, labels) = shared_wam_program();
    let mut vm = WamState::new(code, labels);
    setup_foreign_predicates(&mut vm);
    let key = match args.get(1) {
        Some(k) => k.clone(),
        None => { eprintln!(\"usage: r6_probe <pred/arity>\"); std::process::exit(2); }
    };
    let target = match vm.labels.get(&key) {
        Some(pc) => *pc,
        None => { eprintln!(\"NO_LABEL {}\", key); std::process::exit(3); }
    };
    vm.reset_query();
    vm.cp = 0;
    vm.pc = target;
    let engine = if r6probe::state::cell_wam::delegate_top_level() { \"cells\" } else { \"value\" };
    eprintln!(\"engine={}\", engine);
    let ok = vm.run();
    if let Some(ball) = vm.thrown_ball.clone() {
        eprintln!(\"ball={}.\", render(&vm, &ball));
    }
    eprintln!(\"run={}\", ok);
}
").

%% r6_machine(?Machine, ?EnvArgs): env(1) arguments that pin the machine.
r6_machine(value, ['-u', 'UW_WAM_CELLS']).
r6_machine(cells, ['UW_WAM_CELLS=1']).

%% rust_run(+Mode, +Machine, +Env, +Name, -Out, -Outcome, -Err)
rust_run(Mode, Machine, Env0, Name, Out, Outcome, Err) :-
    r6_bin(Mode, Bin),
    r6_driver(Name, D),
    format(atom(Key), '~w/0', [D]),
    r6_machine(Machine, MArgs),
    findall(KV, ( member(K=V, Env0), format(atom(KV), '~w=~w', [K, V]) ), EnvArgs),
    append([MArgs, EnvArgs, [Bin, Key]], Args),
    process_create(path(env), Args,
                   [stdout(pipe(O)), stderr(pipe(E)), process(Pid)]),
    read_string(O, _, S1), read_string(E, _, S2),
    close(O), close(E),
    process_wait(Pid, _),
    r6_engine_check(Machine, Name, Mode, S2),
    normalize_output(S1, Out),
    Err = S2,
    rust_outcome(S2, Outcome).

r6_engine_check(Machine, Name, Mode, Err) :-
    format(string(Want), "engine=~w\n", [Machine]),
    (   sub_string(Err, _, _, _, Want)
    ->  true
    ;   format(user_error, "ENGINE MISMATCH [~w] ~w: asked for ~w; driver stderr: ~q~n",
               [Mode, Name, Machine, Err]),
        fail
    ).

rust_outcome(Err, Outcome) :-
    (   sub_string(Err, B, _, _, "ball="),
        sub_string(Err, B, _, 0, Tail0),
        sub_string(Tail0, 5, _, 0, Tail),
        sub_string(Tail, E, _, _, ".\n"),
        sub_string(Tail, 0, E, _, BallText),
        catch(term_string(Ball, BallText), _, fail)
    ->  (   Ball = error(Formal, _)
        ->  Outcome = error(Formal)
        ;   Outcome = error(Ball)
        )
    ;   sub_string(Err, _, _, _, "run=true") -> Outcome = true
    ;   sub_string(Err, _, _, _, "run=false") -> Outcome = false
    ;   Outcome = crashed(Err)
    ).

%% bridged_names(+Err, -Names): the UW_CELLS_BRIDGED names of a cell run.
bridged_names(Err, Names) :-
    split_string(Err, "\n", "", Lines),
    findall(N,
            ( member(L, Lines),
              split_string(L, " ", "", ["UW_CELLS_BRIDGED", _ | Rest]),
              atomic_list_concat(Rest, ' ', N) ),
            Names).

% ---------------------------------------------------------------------
% Checks
% ---------------------------------------------------------------------

check(Mode, Machine, Name) :-
    r6_ensure_built(Mode),
    r6_expect(Name, Expect),
    Expect \== machines,
    swi_run(Name, SOut, SOutcome),
    rust_run(Mode, Machine, [], Name, ROut, ROutcome, Err),
    (   Machine == value, Expect = value_differs(VOut, VOutcome)
    ->  WOut = VOut, WOutcome = VOutcome
    ;   Machine == value, Expect = pinned(_, _, VOut, VOutcome)
    ->  WOut = VOut, WOutcome = VOutcome
    ;   Expect = pinned(COut, COutcome, _, _)
    ->  WOut = COut, WOutcome = COutcome
    ;   WOut = SOut, WOutcome = SOutcome
    ),
    (   WOut == ROut, WOutcome =@= ROutcome
    ->  true
    ;   format(user_error,
               'R6B DIVERGENCE [~w, ~w] ~w~n  want: ~q ~q~n  rust: ~q ~q~n  swi : ~q ~q~n  stderr: ~s~n',
               [Mode, Machine, Name, WOut, WOutcome, ROut, ROutcome, SOut, SOutcome, Err]),
        fail
    ).

%% dump/0: every program's SWI, Value and cell answers (development aid).
dump :-
    forall(r6_mode(Mode, _, _), r6_ensure_built(Mode)),
    r6_programs(Ns),
    forall(( r6_mode(Mode, _, _), member(Name, Ns) ),
           ( swi_run(Name, SOut, SOutcome),
             rust_run(Mode, value, [], Name, VOut, VOutcome, _),
             rust_run(Mode, cells, ['UW_WAM_CELLS_STATS'=1], Name, COut, COutcome, CErr),
             bridged_names(CErr, Br),
             format("~w ~w~n  swi  : ~q ~q~n  value: ~q ~q~n  cells: ~q ~q~n  bridged: ~q~n",
                    [Mode, Name, SOut, SOutcome, VOut, VOutcome, COut, COutcome, Br]) )).

%% r6_ported_name(+Bridged): a bridged name R6b moved to cells.
r6_ported_name(N) :-
    memberchk(N, ['findall/3', 'findall/4', 'aggregate_all/3', 'bagof/3',
                  'setof/3', 'forall/2']).
r6_ported_name(N) :-
    sub_atom(N, 0, _, _, r6).

test_wam_rust_r6b_meta_on_cells :-
    run_tests(wam_rust_r6b_meta_on_cells).

:- begin_tests(wam_rust_r6b_meta_on_cells,
               [condition(cargo_available), setup(install_r6_programs)]).

test(matches_expected, [forall(( r6_mode(Mode, _, _), r6_machine(Machine, _),
                                 r6_programs(Ns), member(Name, Ns),
                                 r6_expect(Name, E), E \== machines ))]) :-
    once(check(Mode, Machine, Name)).

test(machines_agree, [forall(( r6_mode(Mode, _, _), r6_expect(Name, machines) ))]) :-
    r6_ensure_built(Mode),
    rust_run(Mode, value, [], Name, VOut, VOutcome, VErr),
    rust_run(Mode, cells, [], Name, COut, COutcome, CErr),
    (   VOut == COut, VOutcome =@= COutcome
    ->  true
    ;   format(user_error,
               'MACHINE DIVERGENCE [~w] ~w~n  value: ~q ~q~n  cells: ~q ~q~n  stderr: ~s~n  ~s~n',
               [Mode, Name, VOut, VOutcome, COut, COutcome, VErr, CErr]),
        fail
    ).

% the ported operations, and the program's own predicates, no longer bridge
test(no_user_code_bridged, [forall(( r6_mode(Mode, _, _), r6_programs(Ns), member(Name, Ns) ))]) :-
    r6_ensure_built(Mode),
    rust_run(Mode, cells, ['UW_WAM_CELLS_STATS'=1], Name, _, _, Err),
    bridged_names(Err, Br),
    include(r6_ported_name, Br, Bad),
    (   Bad == []
    ->  true
    ;   format(user_error, 'BRIDGED [~w] ~w: ~q~n', [Mode, Name, Bad]),
        fail
    ).

% the `unknown` policy overridden at run time (UW_WAM_UNKNOWN), on both
% machines: warning prints SWI's warning on stderr and fails; fail fails
test(unknown_policy_override, [forall(( r6_mode(Mode, _, _), r6_machine(Machine, _),
                                        member(Policy, [warning, fail]) ))]) :-
    r6_ensure_built(Mode),
    rust_run(Mode, Machine, ['UW_WAM_UNKNOWN'=Policy], dyn_unknown_policy, Out, Outcome, Err),
    Out == 'start\nno', Outcome == true,
    (   Policy == warning
    ->  once(sub_string(Err, _, _, _, "Warning: Unknown procedure: r6_nodef_w/1"))
    ;   \+ sub_string(Err, _, _, _, "Warning:")
    ).

:- end_tests(wam_rust_r6b_meta_on_cells).
