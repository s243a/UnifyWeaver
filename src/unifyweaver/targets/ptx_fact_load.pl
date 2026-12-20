:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% ptx_fact_load.pl - load the fact tables of a PTX row lowering, and run
% the load checks the body-shape classifier listed.
%
% Slice 2 of docs/proposals/PTX_PREDICATE_BODIES.md. The classifier
% (ptx_body_shape.pl) accepts some bodies only because of facts it cannot
% see when it runs: "parent/2 has at most one fact per node", "no node is
% both a root and has a parent". It lists those as obligations:
%
%   load_check(at_most_one(PI, key(Ps)))
%   load_check(at_most_answers(N, PI, key(Ps)))
%   load_check(disjoint_keys(P1, P2))
%
% [dot] on #4515: those checks must run when the facts load, before any
% lowering uses them to pick a GPU path. ptx_load_facts/4 is that step.
% It refuses the load, with the obligation and a witness, if any check
% fails, so no kernel is ever built on facts that break one.
%
%   ?- ptx_body_shape(near/4, Program, Report),
%      ptx_load_facts(Report, Program, Facts, Loaded).
%
% Facts is a list of ground facts for the program's fact tables (declared
% with ptx_table/2 or dynamic/1, or defined by ground facts in Program).
% Static facts in Program count too. Loaded is
%
%   loaded{tables: [PI-Rows, ...], checked: Obligations}
%
% with Rows the facts of each table (static then loaded), as terms.
%
% Errors (all error(ptx_load_check_failed(What, Witness), _)):
%   What = Obligation             a listed check failed; Witness shows it
%   What = not_a_table(PI)        a fact for a predicate defined by rules,
%                                 or for one the program does not declare
%   What = not_ground(Fact)       a fact with variables
%   What = not_exact(Fact)        an argument that is not an integer within
%                                 +-2^24 (exact mode, note section 1)
%
% Tested by tests/test_ptx_row_lower.pl.

:- module(ptx_fact_load, [
    ptx_load_facts/4,          % +Report, +Program, +Facts, -Loaded
    ptx_check_obligations/2,   % +Obligations, +Tables (PI-Rows pairs)
    ptx_program_tables/2       % +Program, -PIs
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(pairs)).

fp32_exact_max(16777216).

%% ptx_load_facts(+Report, +Program, +Facts, -Loaded)
ptx_load_facts(Report, Program, Facts, loaded{tables:Tables, checked:Obls}) :-
    must_be(list, Facts),
    ptx_program_tables(Program, PIs),
    maplist(check_fact(PIs), Facts),
    findall(PI-Rows,
            ( member(PI, PIs),
              static_rows(Program, PI, S),
              loaded_rows(Facts, PI, L),
              append(S, L, Rows) ),
            Tables),
    Obls = Report.obligations,
    ptx_check_obligations(Obls, Tables).

%% ptx_program_tables(+Program, -PIs)
%  The fact tables of Program: declared with ptx_table/2 or dynamic/1, or
%  every clause a ground fact. A declared table with a rule is not one
%  (the classifier refuses it too).
ptx_program_tables(Program, PIs) :-
    findall(PI, ( member((:- ptx_table(PI, _)), Program) ), D1),
    findall(PI, ( member((:- dynamic(Spec)), Program), spec_pi(Spec, PI) ), D2),
    findall(PI, ( member(C, Program), clause_pi(C, PI) ), CPs0),
    sort(CPs0, CPs),
    include(all_ground_facts(Program), CPs, D3),
    append([D1, D2, D3], All0),
    sort(All0, All),
    exclude(has_rule(Program), All, PIs).

spec_pi(V, _) :- var(V), !, fail.
spec_pi((A, B), PI) :- !, ( spec_pi(A, PI) ; spec_pi(B, PI) ).
spec_pi(L, PI) :- is_list(L), !, member(S, L), spec_pi(S, PI).
spec_pi(N/A, N/A).

clause_pi((:- _), _) :- !, fail.
clause_pi((H :- _), N/A) :- !, functor(H, N, A).
clause_pi(H, N/A) :- functor(H, N, A).

pi_clauses(Program, N/A, Cls) :-
    findall(H-B, ( member(C, Program), C \= (:- _),
                   ( C = (H :- B) -> true ; H = C, B = true ),
                   functor(H, N, A) ), Cls).

all_ground_facts(Program, PI) :-
    pi_clauses(Program, PI, Cls),
    Cls \== [],
    forall(member(H-B, Cls), ( B == true, ground(H) )).

has_rule(Program, PI) :-
    pi_clauses(Program, PI, Cls),
    member(H-B, Cls),
    \+ ( B == true, ground(H) ), !.

static_rows(Program, PI, Rows) :-
    pi_clauses(Program, PI, Cls),
    findall(H, member(H-_, Cls), Rows).

loaded_rows(Facts, N/A, Rows) :-
    findall(F, ( member(F, Facts), functor(F, N, A) ), Rows).

check_fact(PIs, F) :-
    (   ground(F) -> true ; load_error(not_ground(F), F) ),
    (   callable(F) -> true ; load_error(not_a_table(F), F) ),
    functor(F, N, A),
    (   memberchk(N/A, PIs) -> true ; load_error(not_a_table(N/A), F) ),
    F =.. [_|Args],
    (   forall(member(X, Args), exact_int(X)) -> true ; load_error(not_exact(F), F) ).

exact_int(X) :-
    integer(X),
    fp32_exact_max(M),
    X >= -M, X =< M.

%% ptx_check_obligations(+Obligations, +Tables)
%  Run each listed load check on Tables (PI-Rows pairs). Throws on the
%  first that fails.
ptx_check_obligations(Obls, Tables) :-
    must_be(list, Obls),
    maplist(run_obligation(Tables), Obls).

run_obligation(Tables, O) :-
    (   O = load_check(C) -> true ; domain_error(ptx_load_check, O) ),
    (   check(C, Tables, Witness)
    ->  load_error(O, Witness)
    ;   true
    ).

% check(+Check, +Tables, -Witness) succeeds when the check FAILS, with a
% witness of the failure.
check(at_most_one(PI, key(Ps)), Tables, too_many(Key, Facts)) :-
    over_limit(PI, Ps, 1, Tables, Key, Facts).
check(at_most_answers(N, PI, key(Ps)), Tables, too_many(Key, Facts)) :-
    over_limit(PI, Ps, N, Tables, Key, Facts).
check(disjoint_keys(P1, P2), Tables, in_both(K, F1, F2)) :-
    rows(Tables, P1, R1),
    rows(Tables, P2, R2),
    member(F1, R1), arg(1, F1, K),
    member(F2, R2), arg(1, F2, K2), K2 == K, !.
check(C, _, _) :-
    \+ known_check(C),
    domain_error(ptx_load_check, C).

known_check(at_most_one(_, _)).
known_check(at_most_answers(_, _, _)).
known_check(disjoint_keys(_, _)).

over_limit(PI, Ps, Limit, Tables, Key, Facts) :-
    rows(Tables, PI, Rows),
    findall(K-F, ( member(F, Rows), F =.. [_|As], key_at(Ps, As, K) ), KFs),
    keysort(KFs, Sorted),
    group_pairs_by_key(Sorted, Groups),
    member(Key-Facts, Groups),
    length(Facts, L),
    L > Limit, !.

key_at([], _, []).
key_at([P|Ps], As, [V|Vs]) :- nth1(P, As, V), key_at(Ps, As, Vs).

rows(Tables, PI, Rows) :-
    (   memberchk(PI-Rows, Tables) -> true ; Rows = [] ).

load_error(What, Witness) :-
    throw(error(ptx_load_check_failed(What, Witness), context(ptx_load_facts/4, _))).
