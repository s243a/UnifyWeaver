:- encoding(utf8).
% test_wam_term_builtin_limits.pl
%
% =../2 with a cyclic list, and functor/3 with an arity that no term can have,
% on WAT and Scala. SWI-Prolog raises an error for each of these. Here a query
% has to come back without an answer: it fails, or the runtime stops with an
% error. The checks are here and not in the shared conformance program because
% other targets may still loop on a cyclic list.
%
% A target whose tools are not on PATH is skipped.
%
%   swipl -g "run_tests(wam_term_builtin_limits)" -t halt tests/test_wam_term_builtin_limits.pl
%
% A plain run_tests would also run the conformance suite, whose adapters this
% file uses.

:- use_module(library(plunit)).
:- ensure_loaded(test_wam_cross_target_conformance).

:- dynamic user:tbl_q/1.

user:tbl_q(cyclic_one) :- L = [g|L], _ =.. L.
user:tbl_q(cyclic_two) :- L = [g, 1|L], _ =.. L.
user:tbl_q(cyclic_three) :- L = [g, 1, 2|L], _ =.. L.
user:tbl_q(cyclic_after) :- L = [1, 2|L], _ =.. [g, 3|L].
user:tbl_q(arity_2_32) :- A is 65536 * 65536, functor(_, g, A).
user:tbl_q(arity_2_32_1) :- A is 65536 * 65536 + 1, functor(_, g, A).
user:tbl_q(arity_big) :- functor(_, g, 1000000000).
user:tbl_q(arity_negative) :- A is 0 - 1, functor(_, g, A).
user:tbl_q(closed) :- L = [g, 1, 2, 3, 4, 5], T =.. L, T = g(_, _, _, _, 5).
user:tbl_q(shared_tail) :- L = [a, a], T =.. [g|L], functor(T, _, A), A =:= 2.
user:tbl_q(arity_12) :- functor(T, g, 12), functor(T, N, A), N == g, A =:= 12, T =.. [g|L], U =.. [g|L], U = T.

expected(closed, true).
expected(shared_tail, true).
expected(arity_12, true).

%  Integers have 32 bits on Scala, and is/2 wraps: A is 65536 * 65536 is 0
%  before functor/3 sees it.
known(scala, arity_2_32, true).
known(scala, arity_2_32_1, true).

:- begin_tests(wam_term_builtin_limits).

test(limits, [forall(member(Target, [wat, scala])),
              condition(ct_available(Target)),
              Bad == []]) :-
    findall(q('tbl_q/1', [Q], E),
            ( clause(user:tbl_q(Q), _), ( expected(Q, E) -> true ; E = false ) ), Queries),
    setup_call_cleanup(
        ct_build(Target, [user:tbl_q/1], Queries, Ctx),
        findall(Q-Got,
                ( member(q(K, [Q], E), Queries),
                  catch(ct_run(Target, Ctx, K, [Q], Got), Error,
                        Got = error(Error)),
                  \+ acceptable(E, Got),
                  \+ known(Target, Q, Got) ),
                Bad),
        ct_teardown(Target, Ctx)).

%  A stop is as good as a failure, but not one by the time limit (124).
acceptable(E, E).
acceptable(false, error(Error)) :-
    \+ ( sub_term(Status, Error), Status == 124 ).

:- end_tests(wam_term_builtin_limits).
