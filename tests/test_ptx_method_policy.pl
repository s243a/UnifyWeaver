% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% test_ptx_method_policy.pl - the method policy of
% docs/proposals/PTX_PREDICATE_BODIES.md section 4: ptx_predicate/2
% accepts a predicate by classifying its clauses, not by name, and
% ptx_predicate_plan/5 runs its method list (ptx_predicate.pl). The
% chain on the PTX simulator and SWI is in tests/test_ptx_method_policy.py.
%
%   swipl -q -g run_tests -t halt tests/test_ptx_method_policy.pl

:- use_module(library(plunit)).
:- use_module('../src/unifyweaver/targets/ptx_predicate').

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

near_program(P) :-
    read_file('examples/ptx_tree_distance/tree_distance_definition.pl', A),
    read_file('examples/ptx_rows/near.pl', B),
    append(A, B, P).

decl_tree([root(1), parent(2, 1), parent(3, 1), parent(4, 2),
           parent(5, 2), parent(6, 3), parent(7, 6)]).

plan_with(Decl, Plan) :-
    near_program(P0),
    append(P0, [(:- ptx_predicate(near/4, Decl))], P),
    decl_tree(F),
    ptx_predicate_plan(near/4, P, F, [], Plan).

statuses(Plan, Ss) :-
    findall(M-S, ( member(E, Plan.methods), get_dict(method, E, M),
                   get_dict(status, E, S) ), Ss).

plan_refused(Decl, Formal) :-
    catch(( plan_with(Decl, _), Formal = none ), error(Formal, _), true).

:- begin_tests(ptx_predicate_declaration).

test(named_builder_unchanged) :-
    ptx_predicate(tree_distance/3, [inputs([a-node, b-node]), outputs([dist-int]),
                                    tables([parent/2]), bound(max_depth(64))]),
    ptx_predicate_spec(tree_distance/3, S),
    assertion(S.max_depth == 64).

test(named_builder_still_needs_its_options,
     [throws(error(existence_error(ptx_predicate_option, tables), _))]) :-
    ptx_predicate(tree_distance/3, [inputs([a-node, b-node]), outputs([dist-int]),
                                    bound(max_depth(64))]).

test(any_predicate_is_accepted) :-
    ptx_predicate(near/4, [inputs([a-node, b-node, k-int]), outputs([t-int])]),
    ptx_predicate_spec(near/4, S),
    assertion(S.methods == ["lowered(rows)", "host(swi)"]),
    assertion(S.inputs == [a, b, k]).

test(test_predicate_has_no_outputs) :-
    ptx_predicate(reached/1, [inputs([x-node]), outputs([])]).

test(arity, [throws(error(domain_error(arity_matches_columns(near/4), _), _))]) :-
    ptx_predicate(near/4, [inputs([a-node, b-node]), outputs([t-int])]).

test(tables_come_from_directives,
     [throws(error(domain_error(generic_tables_from_directive(ptx_table/2), _), _))]) :-
    ptx_predicate(near/4, [tables([parent/2])]).

test(bound_comes_from_directives,
     [throws(error(domain_error(generic_bound_from_directive(ptx_bound/2), _), _))]) :-
    ptx_predicate(near/4, [bound(max_depth(8))]).

test(unknown_option, [throws(error(domain_error(ptx_predicate_option, method([])), _))]) :-
    ptx_predicate(near/4, [method([])]).

test(unknown_method, [throws(error(domain_error(ptx_method, rows), _))]) :-
    ptx_predicate(near/4, [methods([rows])]).

test(host_last, [throws(error(domain_error(ptx_method_host_last, _), _))]) :-
    ptx_predicate(near/4, [methods([host(swi), lowered(rows)])]).

test(each_once, [throws(error(domain_error(ptx_methods_each_once, _), _))]) :-
    ptx_predicate(near/4, [methods([lowered(rows), lowered(rows, [ids(7)])])]).

test(needs_a_gpu_method,
     [throws(error(domain_error(ptx_methods_with_a_gpu_method(near/4), _), _))]) :-
    ptx_predicate(near/4, [methods([host(swi)])]).

test(wam_option, [throws(error(domain_error(ptx_wam_option, stack(3)), _))]) :-
    ptx_predicate(near/4, [methods([wam([stack(3)])])]).

test(host_option, [throws(error(domain_error(ptx_host_option, steps(3)), _))]) :-
    ptx_predicate(near/4, [methods([lowered(rows), host(swi, [steps(3)])])]).

test(params_still_frozen, [throws(error(domain_error(first_slice_params(frozen), _), _))]) :-
    ptx_predicate(near/4, [params(learnable)]).

test(generic_export_points_to_the_plan,
     [throws(error(domain_error(ptx_named_builder(use(ptx_predicate_plan/5)), near/4), _))]) :-
    ptx_predicate(near/4, []),
    ptx_predicate_export(near/4, _).

:- end_tests(ptx_predicate_declaration).

:- begin_tests(ptx_predicate_plan).

test(default_plan) :-
    plan_with([], Plan),
    statuses(Plan, Ss),
    assertion(Ss == ["lowered(rows)"-available, "host(swi)"-available]),
    Plan.methods = [L, H],
    assertion(is_dict(L.export)),
    assertion(H.inference_limit == 10000000).

test(wam_when_listed) :-
    plan_with([methods([lowered(rows), wam([]), host(swi)])], Plan),
    statuses(Plan, Ss),
    assertion(Ss == ["lowered(rows)"-available, "wam([])"-skipped, "host(swi)"-available]),
    Plan.methods = [L, W, H],
    assertion(is_dict(L.export)),
    assertion(sub_string(W.reason, _, _, _, "wam_circuit_unsupported")),
    assertion(H.inference_limit == 10000000).

test(declared_order_kept) :-
    plan_with([methods([wam([step_budget(100)]), lowered(rows, [ids(7)])])], Plan),
    statuses(Plan, Ss),
    assertion(Ss == ["wam([step_budget(100)])"-skipped, "lowered(rows,[ids(7)])"-available]).

test(columns_match_mode,
     [throws(error(domain_error(columns_match_mode(near/4, inputs, 3), 2), _))]) :-
    % Arity 4 matches the columns, but near/4's mode has three inputs.
    plan_with([inputs([a-node, b-node]), outputs([t-int, u-int])], _).

test(one_declaration, [throws(error(domain_error(one_ptx_predicate_declaration, near/4), _))]) :-
    near_program(P0),
    append(P0, [(:- ptx_predicate(near/4, [])), (:- ptx_predicate(near/4, []))], P),
    decl_tree(F),
    ptx_predicate_plan(near/4, P, F, [], _).

test(no_gpu_method_refused) :-
    plan_refused([methods([wam([]), host(swi)])], E),
    assertion(E = ptx_no_gpu_method(near/4, [_-_])).

test(named_builder_not_planned,
     [throws(error(domain_error(ptx_predicate_plan_without_named_builder(_), tree_distance/3), _))]) :-
    near_program(P),
    decl_tree(F),
    ptx_predicate_plan(tree_distance/3, P, F, [], _).

test(parity_check_only) :-
    % The program declares tree_distance/3 as named; planning the
    % addendum's generic row predicate with the same flag is refused.
    near_program(P0),
    append(P0, [(:- ptx_named(near/4))], P),
    decl_tree(F),
    catch(ptx_predicate_plan(near/4, P, F, [], _), error(E, _), true),
    assertion(E = ptx_no_gpu_method(near/4, [_-"parity_check_only(named_method)"])).

:- end_tests(ptx_predicate_plan).
