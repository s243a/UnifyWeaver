% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% test_ptx_group.pl - ptx_group/3 declarations and plans (ptx_group.pl,
% docs/proposals/PTX_PREDICATE_BODIES.md section 12). What the members
% share, and their answers, are in tests/test_ptx_group.py.
%
%   swipl -q -g run_tests -t halt tests/test_ptx_group.pl

:- use_module(library(plunit)).
:- use_module('../src/unifyweaver/targets/ptx_group').

here_file(Rel, F) :-
    source_file(here_file(_, _), Here),
    file_directory_name(Here, Dir),
    atomic_list_concat([Dir, '/../', Rel], F).

read_file(Rel, Terms) :-
    here_file(Rel, F),
    setup_call_cleanup(open(F, read, S), read_all(S, Terms), close(S)).

read_all(S, Terms) :-
    read_term(S, T, []),
    (   T == end_of_file -> Terms = [] ; Terms = [T|R], read_all(S, R) ).

facts([root(1), parent(2, 1), parent(3, 1), parent(4, 2)]).

plan(Goals, Plan) :- plan(Goals, [], Plan).

plan(Goals, Extra, Plan) :-
    read_file('examples/ptx_tree_distance/tree_distance_definition.pl', A),
    read_file('examples/ptx_rows/near.pl', B),
    append([A, B, Extra, [(:- ptx_group(g, Goals, []))]], P),
    facts(F),
    ptx_group_plan(g, P, F, [], Plan).

:- begin_tests(ptx_group_declaration).

test(accepted) :-
    ptx_group(g, [near(a, b, k, _), weighted_distance(a, b, w, _)], []).

test(no_options_yet, [throws(error(domain_error(ptx_group_option, max_ops(4000)), _))]) :-
    ptx_group(g, [near(a, b, k, _)], [max_ops(4000)]).

test(members_are_goals, [throws(error(type_error(compound, _), _))]) :-
    ptx_group(g, [near], []).

test(no_members, [throws(error(domain_error(ptx_group_members_nonempty, []), _))]) :-
    ptx_group(g, [], []).

test(input_is_a_column, [throws(error(domain_error(ptx_group_column(3), 2), _))]) :-
    ptx_group(g, [near(a, b, 2, _)], []).

% An output given to another member, or to the same one twice, would be
% unification, which the group does not do.
test(output_as_input, [throws(error(domain_error(ptx_group_outputs_each_once, _), _))]) :-
    ptx_group(g, [weighted_distance(a, b, w, S), near(a, b, S, _)], []).

test(member_twice, [throws(error(domain_error(ptx_group_members_each_once, _), _))]) :-
    ptx_group(g, [near(a, b, k, _), near(a, b, k, _)], []).

:- end_tests(ptx_group_declaration).

:- begin_tests(ptx_group_plan).

test(columns_and_members) :-
    plan([near(a, b, k, _), weighted_distance(b, a, w, _)], P),
    assertion(P.columns == [a, b, k, w]),
    P.members = [N, W],
    assertion(N.goal == "near(a,b,k,_)"),
    assertion(N.columns == [a, b, k]),
    assertion(W.columns == [b, a, w]),
    assertion(W.plan.predicate == "weighted_distance/4").

test(stored_declaration) :-
    ptx_group(stored, [inc(x, _)], []),
    ptx_group_plan(stored, [(:- mode(inc(+, -))), (inc(X, Y) :- Y is X + 1)], [], [], P),
    assertion(P.columns == [x]).

test(unknown_group, [throws(error(existence_error(ptx_group, nobody), _))]) :-
    ptx_group_plan(nobody, [], [], [], _).

test(declared_twice, [throws(error(domain_error(one_ptx_group_declaration, g), _))]) :-
    plan([near(a, b, k, _)], [(:- ptx_group(g, [near(a, b, j, _)], []))], _).

test(input_position_needs_a_column,
     [throws(error(domain_error(ptx_group_input_column("near(a,b,_,_)", 3), _), _))]) :-
    plan([near(a, b, _, _)], _).

test(output_position_needs_a_variable,
     [throws(error(domain_error(ptx_group_output_variable("near(a,b,k,t)", 4), t), _))]) :-
    plan([near(a, b, k, t)], _).

test(member_without_a_mode,
     [throws(error(ptx_group_member_refused("near(a,_)", no_mode(near/2)), _))]) :-
    plan([near(a, _)], _).

test(member_plan_refused,
     [throws(error(ptx_group_member_refused("near(a,b,k,_)", domain_error(ptx_method, rows)), _))]) :-
    plan([near(a, b, k, _)], [(:- ptx_predicate(near/4, [methods([rows])]))], _).

% A group's match covers one lowered method's priors ([dot] on #4616), and
% every declaration holds one lowered(rows, ...), with the host last.
test(two_lowered_methods,
     [throws(error(ptx_group_member_refused("near(a,b,k,_)",
                                            domain_error(ptx_methods_each_once, _)), _))]) :-
    plan([near(a, b, k, _)],
         [(:- ptx_predicate(near/4, [methods([lowered(rows), lowered(rows, [ids(4)]), host(swi)])]))],
         _).

test(host_only_last, [throws(error(ptx_group_member_refused(_, domain_error(ptx_method_host_last, _)), _))]) :-
    plan([near(a, b, k, _)],
         [(:- ptx_predicate(near/4, [methods([host(swi), lowered(rows)])]))], _).

test(member_without_inputs,
     [throws(error(domain_error(ptx_group_member_with_inputs, "one(_)"), _))]) :-
    plan([one(_)], [(:- mode(one(-))), one(1)], _).

test(named_builder_is_no_member,
     [throws(error(domain_error(ptx_group_member_not_the_named_builder, _), _))]) :-
    plan([near(a, b, k, _), tree_distance(a, b, _)], _).

test(column_types_agree) :-
    types([a-node, b-node, w-int], [near(a, b, k, _), weighted_distance(a, b, w, _)], P),
    assertion(P.columns == [a, b, k, w]).

test(column_types_differ,
     [throws(error(domain_error(ptx_group_column_type(k), [int, node]), _))]) :-
    types([a-node, b-node, w-int], [near(a, b, k, _), weighted_distance(a, k, w, _)], _).

types(Inputs, Goals, P) :-
    plan(Goals, [(:- ptx_predicate(near/4, [inputs([a-node, b-node, k-int])])),
                 (:- ptx_predicate(weighted_distance/4, [inputs(Inputs)]))], P).

:- end_tests(ptx_group_plan).
