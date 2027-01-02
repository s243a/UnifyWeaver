:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% test_ptx_closure_search.pl - which closures, updates and declarations
% ptx_closure_search.pl takes, and why it refuses the others. What they compute
% is in tests/test_ptx_search.py.
%
%   swipl -q -g run_tests -t halt tests/test_ptx_closure_search.pl

:- use_module(library(plunit)).
:- use_module('../src/unifyweaver/targets/ptx_closure_sweep').
:- use_module('../src/unifyweaver/targets/ptx_closure_search').

terms(Text, Ts) :-
    setup_call_cleanup(open_string(Text, S), read_all(S, Ts), close(S)).

read_all(S, Ts) :-
    read_term(S, T, []),
    (   T == end_of_file -> Ts = [] ; Ts = [T|R], read_all(S, R) ).

example(File, Ts) :-
    source_file(ptx_closure_sweep:ptx_closure_sweep(_, _, _, _), F),
    file_directory_name(F, Dir),
    atomic_list_concat([Dir, '/../../../examples/ptx_category_neighbours/', File], Path),
    setup_call_cleanup(open(Path, read, In), read_all(In, Ts), close(In)).

program(P) :- maplist(example, ['span.pl', 'closest.pl', 'updates.pl'], Tss), append(Tss, P).

%  The example with changes: From=To puts the terms of one text for a term that is a variant of
%  the other, and +Text adds terms.
changed(Changes, P) :-
    program(P0), foldl(change, Changes, P0, P).

change(+Text, P0, P) :- !, terms(Text, More), append(P0, More, P).
change(From=To, P0, P) :-
    terms(From, [Old]), terms(To, New),
    append(Before, [T | After], P0), T =@= Old, !,
    append([Before, New, After], P).

update_refused(Changes, Why) :-
    changed(Changes, P),
    catch(( ptx_closure_update(span_after/2, P, _), Why = accepted ), error(ptx_sweep_refused(Why), _), true).

plan_refused(Changes, Why) :- plan_refused(cpu_gpu, Changes, Why).
plan_refused(Build, Changes, Why) :-
    changed(Changes, P),
    catch(( ptx_update_plan(span_after/2, closest/2, P, Build, _), Why = accepted ), error(ptx_sweep_refused(Why), _), true).

:- begin_tests(ptx_closure_search).

test(a_set, S == search{predicate:"affected/1", start:"seed/1", links:"broader/2", from:2, to:1, holds:bit,
                        begin:[[give, v]], visit:[[take, v], [send, v]]}) :-
    program(P), ptx_closure_search(affected/1, P, S).

test(columns, S == search{predicate:"new/2", start:"affected/1", links:"after/2", from:1, to:2, holds:columns,
                          begin:[[send, v]], visit:[[take, v], [send, v]]}) :-
    program(P), ptx_closure_search(new/2, P, S).

% Each looks like one of them and means something else.
test(look_alikes, [forall(member(PI-Text, [
        same/2-":- table same/2. same(P, D) :- broader(D, P), affected(D). same(P, D) :- broader(D, P), same(D, D).",
        back/2-":- table back/2. back(P, D) :- broader(D, P), affected(D). back(P, D) :- broader(P, C), back(C, D).",
        short/2-":- table short/2. short(P, D) :- broader(D, P), affected(D). short(P, P) :- broader(C, P), short(C, P).",
        loose/2-":- table loose/2. loose(P, D) :- broader(D, P), affected(_). loose(P, D) :- broader(C, P), loose(C, D).",
        other/2-":- table other/2. other(P, D) :- broader(D, P), affected(D). other(P, D) :- broader(C, P), old(C, D).",
        both/1-":- table both/1. both(D) :- seed(D). both(D) :- both(P), broader(D, P), \\+ gone(D, P).",
        loop/1-":- table loop/1. loop(D) :- seed(D). loop(D) :- loop(P), broader(P, P).",
        cut/1-":- table cut/1. cut(D) :- seed(D), !. cut(D) :- cut(P), broader(D, P).",
        bound/1-":- table bound/1. bound(1) :- seed(1). bound(D) :- bound(P), broader(D, P)."])),
        Why == not_a_search(PI)]) :-
    changed([+Text], P),
    catch(( ptx_closure_search(PI, P, _), Why = accepted ), error(ptx_sweep_refused(Why), _), true).

test(another_number_of_clauses, Why == clauses(twice/1, 3, 2)) :-
    changed([+":- table twice/1. twice(D) :- seed(D). twice(D) :- twice(P), broader(D, P). twice(D) :- twice(P), broader(P, D)."], P),
    catch(ptx_closure_search(twice/1, P, _), error(ptx_sweep_refused(Why), _), true).

% Tabling by a mode, or not at all, gives other answers, or none.
test(how_it_is_tabled, [forall(member(To-Why, [
        "true_of(1)."-not_tabled(old/2),
        ":- table old(_, min)."-not_tabled(old/2),
        ":- table old/2. :- table old/2."-not_tabled(old/2),
        ":- table old/2 as subsumptive."-not_tabled(old/2)])), Got == Why]) :-
    update_refused([":- table old/2."=To], Got).

test(what_else_is_said, [forall(member(Text-Why, [
        ":- table lost/2."-directive((:- table lost/2)),
        ":- table gone/2."-directive((:- table gone/2)),
        ":- dynamic(affected/1)."-dynamic(affected),
        ":- initialization(retractall(gone(_, _)))."-directive((:- initialization(retractall(gone(_, _))))),
        "term_expansion(a, b)."-rewriting_rule(term_expansion),
        "aggregate_all(count, _, 0)."-rewriting_rule(aggregate_all),
        "come(X, X)."-fact_not_ground(come(_, _)),
        "gone(X, Y) :- broader(Y, X)."-not_a_fact_table(gone/2)])), true]) :-
    update_refused([+Text], Got),
    ( Why = directive((:- D)) -> Got =@= directive(D) ; Got = fact_not_ground(_) -> Why = fact_not_ground(_) ; Got == Why ).

test(the_whole_update) :- update_refused([], accepted).

% The links or the edges the other way round: still one program, with the columns changed over.
test(the_other_direction, Got == [1-2, 2-1, 2-1]) :-
    program(P0), maplist(turned, P0, P),
    ptx_closure_update(span_after/2, P, U),
    Got = [U.affected.from-U.affected.to, U.old.from-U.old.to, U.new.from-U.new.to].

test(affected_over_the_links_after, accepted == Why) :-
    update_refused(["affected(D) :- affected(P), broader(D, P)."="affected(D) :- affected(P), after(D, P)."], Why).

test(parts_that_dont_fit, [forall(member(From=To-Why, [
        "span_after(P, N) :- span(P, N0), lost(P, L), won(P, W), N is N0 - L + W."=
            "span_after(P, N) :- span(P, N0), lost(P, L), won(P, W), N is N0 + L - W."-not_an_update(span_after/2),
        "span_after(P, N) :- span(P, N0), lost(P, L), won(P, W), N is N0 - L + W."=
            "span_after(P, N) :- span(P, N0), won(P, L), lost(P, W), N is N0 - L + W."-_,
        "lost(P, N) :- aggregate_all(count, ( old(P, D), \\+ old(D, P) ), N)."=
            "lost(P, N) :- aggregate_all(count, old(P, _), N)."-not_a_count_of_a_search(lost/2),
        "lost(P, N) :- aggregate_all(count, ( old(P, D), \\+ old(D, P) ), N)."=
            "lost(P, N) :- aggregate_all(count, ( old(P, D), \\+ new(D, P) ), N)."-not_a_count_of_a_search(lost/2),
        "lost(P, N) :- aggregate_all(count, ( old(P, D), \\+ old(D, P) ), N)."=
            "lost(P, N) :- aggregate_all(count, ( new(P, D), \\+ new(D, P) ), N)."-_,
        "after(C, P) :- broader(C, P), \\+ gone(C, P)."=
            "after(C, P) :- broader(C, P), \\+ gone(P, C)."-not_the_links_after(after/2),
        "after(C, P) :- come(C, P)."="after(C, P) :- come(P, C)."-not_the_links_after(after/2),
        "seed(C) :- gone(C, _)."="seed(C) :- gone(_, C)."-not_the_changed_links(seed/1),
        "seed(C) :- come(C, _)."="seed(C) :- gone(C, _)."-not_the_changed_links(seed/1),
        "affected(D) :- affected(P), broader(D, P)."="affected(D) :- affected(P), broader(P, D)."-mixed_directions(affected/1, old/2),
        "affected(D) :- affected(P), broader(D, P)."="affected(D) :- affected(P), come(D, P)."-two_tables(broader/2, come/2),
        "span(P, N) :- aggregate_all(count, ( below(P, D), \\+ below(D, P) ), N)."=
            "span(P, N) :- aggregate_all(count, below(P, _), N)."-_,
        "span(P, N) :- aggregate_all(count, ( below(P, D), \\+ below(D, P) ), N)."=
            "span(P, N) :- aggregate_all(count, ( below(D, P), \\+ below(P, D) ), N)."-_])), true]) :-
    update_refused([From=To], Got), Got \== accepted, ( var(Why) -> true ; Got == Why ).

% ---- What runs where
test(builds, [forall(member(B-Crosses, [
        cpu-[],
        cpu_counts-["broader/2"-copy, "children/2"-copy, "span/2"-copy, "closest/2"-answers],
        cpu_gpu-["broader/2"-copy, "children/2"-copy, "span/2"-copy, "old/2"-layout, "new/2"-layout, "lost/2"-counts,
                 "won/2"-counts, "below/2"-layout, "span/2"-counts, "closest/2"-answers]])), Got == Crosses]) :-
    program(P), ptx_update_plan(span_after/2, closest/2, P, B, Plan),
    findall(W-K, ( member(C, Plan.crosses), get_dict(what, C, W), get_dict(kind, C, K) ), Got).

test(no_such_build, Why == no_such_build(mostly_gpu)) :- plan_refused(mostly_gpu, [], Why).

test(declarations, [forall(member(To-Why, [
        ""-no_place("old/2"),
        "run(cpu_gpu, [old/2], gpu, [sweep])."-no_place("new/2"),
        "run(cpu_gpu, [old/2, new/2], gpu, [sweep]). run(cpu_gpu, [new/2], cpu, [sweep])."-places("new/2", _),
        "run(cpu_gpu, [old/2, new/2], gpu, [sweep]). run(cpu_gpu, [lots/2], cpu, [sweep])."-not_in_the_program(lots/2),
        "run(cpu_gpu, [old/2, new/2], gpu, [])."-methods("old/2", []),
        "run(cpu_gpu, [old/2, new/2], gpu, sweep)."-methods("old/2", sweep),
        "run(cpu_gpu, [old/2, new/2], gpu, [sweep, sweep])."-methods("old/2", _),
        "run(cpu_gpu, [old/2, new/2], tpu, [sweep])."-side("old/2", tpu),
        "run(cpu_gpu, [old/2, new/2], gpu, [guess])."-no_way_to("old/2", guess, gpu),
        "run(cpu_gpu, [old/2, new/2], gpu, [search(64), sweep])."-only_planned("old/2", search(64), gpu),
        "run(cpu_gpu, [old/2, new/2], cpu, [search(0)])."-limit("old/2", search(0)),
        "run(cpu_gpu, [old/2, new/2], cpu, [search(many)])."-limit("old/2", search(many)),
        "run(cpu_gpu, [old/2, new/2], cpu, [search(2000)])."-no_way_to("old/2", search(2000), cpu),
        "run(cpu_gpu, [old/2, new/2], cpu, [sweep, search(64)])."-never_reached("old/2", search(64)),
        "run(cpu_gpu, [old/2, new/2], cpu, [search(64), search(64)])."-methods("old/2", _),
        "run(cpu_gpu, [old/2, new/2], cpu, [search(64), search(8)])."-never_reached("old/2", search(8)),
        "run(cpu_gpu, [old/2, new/2], cpu, [sweep])."-counted_elsewhere("lost/2"),
        "run(cpu_gpu, [old/2], gpu, [sweep]). run(cpu_gpu, [new/2], cpu, [sweep])."-counted_elsewhere("won/2"),
        "run(cpu_gpu, [old/2, new/2], _, [sweep])."-declaration(_),
        "run(cpu_gpu, old/2, gpu, [sweep])."-declaration(old/2)])), true]) :-
    plan_refused(["run(cpu_gpu, [old/2, new/2], gpu, [sweep])."=To], Got),
    subsumes_term(Why, Got).

test(what_is_kept, [forall(member(To-Why, [
        ""-kept([], ["broader/2", "children/2", "span/2"]),
        "kept(cpu_gpu, [broader/2, span/2], cpu, [gpu])."-kept(["broader/2", "span/2"], _),
        "kept(cpu_gpu, [broader/2, children/2, span/2, span/2], cpu, [gpu])."-kept(_, _),
        "kept(cpu_gpu, [broader/2, children/2, span/2], gpu, [])."-only_planned("broader/2", owner, gpu),
        "kept(cpu_gpu, [broader/2, children/2, span/2], cpu, [])."-copies("broader/2", [], [gpu])])), true]) :-
    plan_refused(["kept(cpu_gpu, [broader/2, children/2, span/2], cpu, [gpu])."=To], Got),
    subsumes_term(Why, Got).

test(a_card_without_the_picks_tables, Why == sweeps_without_the_pick("old/2")) :-
    plan_refused(["run(cpu_gpu, [closest/2], gpu, [pick])."="run(cpu_gpu, [closest/2], cpu, [pick]).",
                  "kept(cpu_gpu, [broader/2, children/2, span/2], cpu, [gpu])."="kept(cpu_gpu, [broader/2, children/2, span/2], cpu, [])."], Why).

test(only_recount, Why == methods("span_after/2", [recount])) :-
    plan_refused(["run(cpu_gpu, [span_after/2], cpu, [add, recount])."="run(cpu_gpu, [span_after/2], cpu, [recount])."], Why).

:- end_tests(ptx_closure_search).

%  broader(Child, Parent) written as broader(Parent, Child), and gone, come and after with it.
turned(T0, T) :-
    (   var(T0) -> T = T0
    ;   T0 = (H0 :- B0) -> turned(H0, H), turned(B0, B), T = (H :- B)
    ;   T0 =.. [F, A, B], memberchk(F, [broader, gone, come, after]) -> T =.. [F, B, A]
    ;   T0 =.. [F | As0], \+ T0 = (:- _), memberchk(F, [',', \+, aggregate_all, min]) -> maplist(turned, As0, As), T =.. [F | As]
    ;   T = T0 ).
