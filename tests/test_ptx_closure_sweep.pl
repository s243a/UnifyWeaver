% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% test_ptx_closure_sweep.pl - which programs ptx_closure_sweep.pl takes, sweeps
% and picks, and what it makes of them. Their answers are in tests/test_ptx_sweep.py.
%
%   swipl -q -g run_tests -t halt tests/test_ptx_closure_sweep.pl

:- use_module(library(plunit)).
:- use_module('../src/unifyweaver/targets/ptx_closure_sweep').

terms(Text, Ts) :-
    setup_call_cleanup(open_string(Text, S), read_all(S, Ts), close(S)).

read_all(S, Ts) :-
    read_term(S, T, []),
    (   T == end_of_file -> Ts = [] ; Ts = [T|R], read_all(S, R) ).

base("below(P, D) :- broader(D, P).").
step("below(P, D) :- broader(C, P), below(C, D).").
count("span(P, N) :- aggregate_all(count, ( below(P, D), \\+ below(D, P) ), N).").
head(":- dynamic(broader/2). :- table below/2. :- mode(span(+, -)).").

%  The program with some of its parts replaced.
sweep(Changes, Sweep) :- sweep(Changes, [], Sweep).

sweep(Changes, Options, Sweep) :-
    findall(T, ( member(Part, [head, base, step, count]),
                 (   member(Part=T, Changes) -> true ; call(Part, T) ) ), Texts),
    findall(M, member(more=M, Changes), More),
    append(Texts, More, All),
    atomic_list_concat(All, '\n', Text),
    terms(Text, Program),
    ptx_closure_sweep(span/2, Program, Options, Sweep).

refused(Changes, Why) :-
    catch(( sweep(Changes, _), Why = accepted ), error(ptx_sweep_refused(Why), _), true).

:- begin_tests(ptx_closure_sweep).

test(the_program, S == sweep{
        predicate:"span/2", closure:"below/2", table:"broader/2", node:2, next:1, own_loop:excluded,
        seed:[[or_bit]],
        visit:[[ld, v], [skip_if_zero, v], [popc, n, v], [add_count, n], [clear], [push_or, v]]}) :-
    sweep([], S).

test(the_example_file) :-
    source_file(ptx_closure_sweep:ptx_closure_sweep(_, _, _, _), F),
    file_directory_name(F, Dir),
    atomic_list_concat([Dir, '/../../../examples/ptx_category_neighbours/span.pl'], Example),
    setup_call_cleanup(open(Example, read, In), read_all(In, Program), close(In)),
    ptx_closure_sweep(span/2, Program, [], S),
    sweep([], S1),
    S == S1.

test(own_loop_counted, X == included) :-
    sweep([count="span(P, N) :- aggregate_all(count, below(P, D), N)."], S), X = S.own_loop.

% Counted from the other end: how many lie above.
test(other_end, X == 1-2) :-
    sweep([count="span(D, N) :- aggregate_all(count, ( below(P, D), \\+ below(D, P) ), N)."], S),
    X = S.node-S.next.

test(links_the_other_way, X == 1-2) :-
    sweep([base="below(P, D) :- broader(P, D).", step="below(P, D) :- broader(P, C), below(C, D)."], S),
    X = S.node-S.next.

test(recursion_first_or_last, [forall(member(Step, [
        "below(P, D) :- below(C, D), broader(C, P).",
        "below(P, D) :- below(P, C), broader(D, C).",
        "below(P, D) :- broader(D, C), below(P, C)."])), X == 2-1]) :-
    sweep([step=Step], S), X = S.node-S.next.

test(wider_table, X == "broader/4"-3-1) :-
    sweep([head=":- dynamic(broader/4). :- table below/2. :- mode(span(+, -)).",
           base="below(P, D) :- broader(D, _, P, _).",
           step="below(P, D) :- broader(C, _, P, _), below(C, D)."], S),
    X = S.get(table)-S.node-S.next.

test(directives_that_change_nothing) :-
    sweep([more=":- discontiguous(below/2). :- table other/3. :- ptx_table(broader/2, [max_answers(9)]). other(1, 2, 3)."], _),
    sweep([head=":- dynamic(broader/2). :- table below/2, other/2. :- mode(span(+, -)). :- mode(other(+, -))."], _).

test(facts_in_the_program) :-
    sweep([head=":- table below/2. :- mode(span(+, -)). broader(1, 2)."], _).

test(refusals, [forall(member(Changes-Why, [
        % the closure has to be a set of all its answers
        [head=":- dynamic(broader/2). :- mode(span(+, -))."]-not_tabled(below/2),
        [head=":- dynamic(broader/2). :- table below(_, min). :- mode(span(+, -))."]-not_tabled(below/2),
        [more=":- table below(_, max)."]-not_tabled(below/2),
        [head=":- dynamic(broader/2). :- table below/2 as subsumptive. :- mode(span(+, -))."]-not_tabled(below/2),
        [more=":- dynamic(below/2)."]-dynamic(below/2),
        % exactly the two clauses
        [base=""]-one_base_clause(below/2),
        [step=""]-one_recursive_clause(below/2),
        [more="below(P, D) :- broader(P, D)."]-one_base_clause(below/2),
        [more="below(1, 2)."]-one_base_clause(below/2),
        [step="below(P, D) :- below(P, C), below(C, D)."]-nonlinear_recursion(below/2),
        [step="below(P, D) :- broader(C, P), below(C, D), C > 2."]-_,
        [step="below(P, D) :- broader(C, P), \\+ below(C, D)."]-_,
        [step="below(P, D) :- broader(C, P), below(D, C)."]-_,
        [step="below(P, D) :- broader(C, P), below(P, D)."]-_,
        [step="below(P, D) :- broader(P, C), below(C, D)."]-mixed_directions(below/2),
        [step="below(P, D) :- other(C, P), below(C, D)."]-two_tables(broader/2, other/2),
        [base="below(P, D) :- broader(D, P), D > 1."]-_,
        [base="below(P, P) :- broader(P, P)."]-head_arguments(below/2),
        [base="below(P, 3) :- broader(3, P)."]-head_arguments(below/2),
        % the table holds ground facts and nothing else
        [more="broader(X, Y) :- likes(X, Y)."]-not_a_fact_table(broader/2),
        [more="broader(1, _)."]-_,
        [head=":- table below/2. :- mode(span(+, -))."]-undefined(broader/2),
        [more=":- table broader(_, min)."]-directive(_),
        [more=":- table broader/2."]-directive(_),
        [head=":- dynamic(broader/2). :- table below/2, broader/2. :- mode(span(+, -))."]-directive(_),
        [more=":- multifile(broader/2)."]-directive(_),
        [more=":- dynamic(span/2)."]-directive(_),
        [more=":- table span/2."]-directive(_),
        [more="term_expansion(broader(X, Y), broader(Y, X))."]-rewriting_rule(term_expansion),
        [more="goal_expansion(below(X, Y), below(Y, X))."]-rewriting_rule(goal_expansion),
        % the count
        [head=":- dynamic(broader/2). :- table below/2."]-needs_mode_in_out(span/2),
        [head=":- dynamic(broader/2). :- table below/2. :- mode(span(-, -))."]-needs_mode_in_out(span/2),
        [more="span(0, 0)."]-one_clause(span/2),
        [count="span(P, N) :- aggregate_all(sum(D), below(P, D), N)."]-aggregate(_),
        [count="span(P, N) :- aggregate_all(count, ( below(P, D), D > 3 ), N)."]-goal_beside_the_closure(_),
        [count="span(P, N) :- aggregate_all(count, ( below(P, D), \\+ below(P, D) ), N)."]-goal_beside_the_closure(_),
        [count="span(P, N) :- aggregate_all(count, below(P, P), N)."]-closure_arguments(_),
        [count="span(P, N) :- aggregate_all(count, below(P, 7), N)."]-closure_arguments(_),
        [count="span(P, N) :- aggregate_all(count, below(P, D), N), N > 0."]-not_an_aggregate(span/2),
        [count="span(P, N) :- aggregate_all(count, below(P, _), 3)."]-result_not_the_output(span/2)
    ]))]) :-
    refused(Changes, Got),
    (   Got \== accepted, subsumes_term(Why, Got) -> true
    ;   format(user_error, "~q gave ~q~n", [Changes, Got]), fail ).

% A wider table's other columns are free: a value or a join would drop links.
test(link_conditions, [forall(member(Link, ["broader(C, P, 3)", "broader(C, P, P)", "broader(C, P, D)"]))]) :-
    format(string(Step), "below(P, D) :- ~s, below(C, D).", [Link]),
    refused([head=":- dynamic(broader/3). :- table below/2. :- mode(span(+, -)).",
             base="below(P, D) :- broader(D, P, _).", step=Step], Got),
    Got \== accepted.

test(sketches_are_named_and_refused, [forall(member(C, [hll(4096), kmv(512)])),
                                      error(ptx_sweep_refused(count_not_built(C)))]) :-
    sweep([], [count(C)], _).

test(exact_can_be_said) :- sweep([], [count(exact)], _).

:- end_tests(ptx_closure_sweep).

%  The pick, with some of its parts replaced as above.
children("children(P, W) :- aggregate_all(count, broader(_, P), W).").
closest("closest(X, P) :- aggregate_all(min(N, P1), ( ~s ), min(_, P)).").
goals("broader(X, P1), children(P1, W), W >= 2, W =< 32, span(P1, N)").
modes(":- mode(children(+, -)). :- mode(closest(+, -)).").

pick(Changes, Pick) :-
    findall(T, ( member(Part, [head, base, step, count, modes, children]),
                 (   member(Part=T, Changes) -> true ; call(Part, T) ) ), Texts),
    (   member(goals=Goals, Changes) -> true ; goals(Goals) ),
    (   member(closest=C, Changes) -> true ; closest(C) ),
    (   sub_string(C, _, _, _, "~s") -> format(string(Closest), C, [Goals]) ; Closest = C ),
    findall(M, member(more=M, Changes), More),
    append([Texts, [Closest], More], All),
    atomic_list_concat(All, '\n', Text),
    terms(Text, Program),
    ptx_closure_pick(closest/2, Program, Pick).

pick_refused(Changes, Why) :-
    catch(( pick(Changes, _), Why = accepted ), error(ptx_sweep_refused(Why), _), true).

:- begin_tests(ptx_closure_pick).

test(the_program, P-S == pick{
        predicate:"closest/2", table:"broader/2", asker:1, offered:2, degree:2, sweep:S,
        visit:[[ld_count, r0, degree], [skip_unless, ge, r0, 2], [skip_unless, le, r0, 32],
               [ld_count, r1, closure], [keep_min, r1]]}-S) :-
    pick([], P), sweep([], S).

test(the_example_files) :-
    source_file(ptx_closure_sweep:ptx_closure_sweep(_, _, _, _), F),
    file_directory_name(F, Dir),
    findall(Ts, ( member(Name, [span, closest]),
                  atomic_list_concat([Dir, '/../../../examples/ptx_category_neighbours/', Name, '.pl'], File),
                  setup_call_cleanup(open(File, read, In), read_all(In, Ts), close(In)) ), Tss),
    append(Tss, Program),
    ptx_closure_pick(closest/2, Program, P),
    pick([], P1),
    P == P1.

test(goals_stay_in_their_order, V == [[ld_count, r0, closure], [skip_unless, gt, r0, 0], [ld_count, r1, degree],
                                      [skip_unless, lt, r1, 9], [keep_min, r0]]) :-
    pick([goals="broader(X, P1), span(P1, N), N > 0, children(P1, W), W < 9"], P), V = P.visit.

test(no_limits, V-D == [[ld_count, r0, closure], [keep_min, r0]]-0) :-
    pick([goals="broader(X, P1), span(P1, N)"], P), V = P.visit, D = P.degree.

test(other_columns, A-O-D == 2-1-1) :-        % the closest child, by the parents that it has
    pick([goals="broader(P1, X), children(P1, W), W >= 2, span(P1, N)",
          children="children(P, W) :- aggregate_all(count, broader(P, _), W)."], P),
    A = P.asker, O = P.offered, D = P.degree.

test(refusals, [forall(member(Changes-Why, [
        [goals="span(P1, N), broader(X, P1)"]-not_a_link(_),
        [goals="broader(X, P1)"]-key_not_a_count(closest/2),
        [goals="broader(X, P1), children(P1, N), N >= 2"]-no_closure_counted(closest/2),
        [goals="broader(X, P1), W >= 2, children(P1, W), span(P1, N)"]-not_a_count_yet(_),
        [goals="broader(X, P1), N >= 2, span(P1, N)"]-not_a_count_yet(_),
        [goals="broader(X, P1), children(P1, W), X > 2, span(P1, N)"]-link_condition(_),
        [goals="broader(X, P1), children(P1, W), P1 > 2, span(P1, N)"]-not_a_count_yet(_),
        [goals="broader(X, P1), children(P1, W), W >= K, span(P1, N)"]-not_a_u32(_),
        [goals="broader(X, P1), children(P1, W), W >= -1, span(P1, N)"]-not_a_u32(-1),
        [goals="broader(X, P1), children(P1, W), W =< 4294967296, span(P1, N)"]-not_a_u32(4294967296),
        [goals="broader(X, P1), children(P1, W), W >= 2.0, span(P1, N)"]-not_a_u32(_),
        [goals="broader(X, P1), children(P1, W), W =:= 2, span(P1, N)"]-_,
        [goals="broader(X, P1), children(P1, W), 2 =< W, span(P1, N)"]-not_a_count_yet(_),
        [goals="broader(X, P1), children(P1, W), W < N, span(P1, N)"]-not_a_u32(_),
        [goals="broader(X, P1), children(P1, N), span(P1, N)"]-not_a_count(_),
        [goals="broader(X, P1), children(P1, 2), span(P1, N)"]-not_a_count(_),
        [goals="broader(X, P1), children(X, W), W >= 2, span(P1, N)"]-link_condition(_),
        [goals="broader(X, P1), span(P1, P)"]-_,
        [goals="broader(X, P1), span(P1, M), span(P1, N)"]-two_counts(closure),
        [goals="broader(X, P1), span(P1, N), \\+ span(P1, 3)"]-_,
        [goals="( broader(X, P1) ; broader(P1, X) ), span(P1, N)"]-_,
        [goals="broader(X, P1), ( span(P1, N) ; N = 0 )"]-_,
        [goals="broader(X, X), span(P1, N)"]-_,
        [goals="broader(X, P1), G, span(P1, N)"]-_,
        [goals="other(X, P1), span(P1, N)", more="other(1, 2)."]-two_tables(other/2, span/2),
        [closest="closest(X, P) :- aggregate_all(max(N, P1), ( ~s ), max(_, P))."]-aggregate(_),
        [closest="closest(X, P) :- aggregate_all(min(N), ( ~s ), P)."]-aggregate(_),
        [closest="closest(X, P) :- aggregate_all(min(N, X), ( ~s ), min(_, P))."]-_,
        [closest="closest(X, P) :- aggregate_all(min(N, P1-W), ( ~s ), min(_, P))."]-_,
        [closest="closest(X, P) :- aggregate_all(min(N, N), ( ~s ), min(_, P))."]-_,
        [closest="closest(X, P) :- aggregate_all(min(P1, N), ( ~s ), min(_, P))."]-_,
        [closest="closest(X, P) :- aggregate_all(min(N, P1), ( ~s ), min(P, _))."]-result_not_the_output(closest/2),
        [closest="closest(X, P) :- aggregate_all(min(N, P1), ( ~s ), min(P, P))."]-result_not_the_output(closest/2),
        [closest="closest(X, P) :- aggregate_all(min(N, P1), ( ~s ), min(3, P))."]-result_not_the_output(closest/2),
        [closest="closest(X, P) :- aggregate_all(min(N, P1), ( ~s ), min(_, P)), P > 1."]-not_an_aggregate(closest/2),
        [closest="closest(X, X) :- aggregate_all(min(N, P1), ( ~s ), min(_, X))."]-head_arguments(closest/2),
        [closest=""]-one_clause(closest/2),
        [more="closest(0, 0)."]-one_clause(closest/2),
        [modes=":- mode(children(+, -))."]-needs_mode_in_out(closest/2),
        [modes=":- mode(closest(+, -))."]-needs_mode_in_out(children/2),
        [more=":- table closest/2."]-directive(_),
        [more=":- table children/2."]-directive(_),
        [more=":- dynamic(closest/2)."]-directive(_),
        [more=":- table broader(_, min)."]-directive(_),
        [more="goal_expansion(children(X, Y), span(X, Y))."]-rewriting_rule(goal_expansion),
        [children="children(P, W) :- aggregate_all(count, broader(P, P), W)."]-link_condition(_),
        [children="children(P, W) :- aggregate_all(count, broader(3, P), W)."]-link_condition(_),
        [children="children(P, W) :- aggregate_all(count, broader(W, P), W)."]-link_condition(_),
        [children="children(P, W) :- aggregate_all(count, broader(_, _), W)."]-link_condition(_),
        [children="children(P, W) :- aggregate_all(count, broader(_, P), 3)."]-head_arguments(children/2),
        [children="children(3, W) :- aggregate_all(count, broader(_, 3), W)."]-head_arguments(children/2),
        [children="children(P, W) :- aggregate_all(count, ( broader(C, P), C > 2 ), W)."]-_,
        [children="children(1, 2). children(2, 2)."]-one_clause(children/2),
        [count="span(P, N) :- aggregate_all(count, below(P, D), N)."]-own_loop_included(span/2),
        [head=":- dynamic(broader/2). :- mode(span(+, -))."]-not_tabled(below/2)
    ]))]) :-
    pick_refused(Changes, Got),
    (   Got \== accepted, subsumes_term(Why, Got) -> true
    ;   format(user_error, "~q gave ~q~n", [Changes, Got]), fail ).

:- end_tests(ptx_closure_pick).
