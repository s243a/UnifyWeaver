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

% Several lowered methods: each wider than the one before.
width_error(Ms, E) :-
    catch(( ptx_predicate(near/4, [methods(Ms)]), E = none ), error(E, _), true).

test(lowered_by_width) :-
    forall(member(Ms, [[lowered(rows, [widths([e/2-1])]), lowered(rows, [widths([e/2-3])]), host(swi)],
                       [lowered(rows, [widths([e/2-1])]), lowered(rows)],
                       [lowered(rows, [widths([e/2-1, f/1-2])]), lowered(rows, [widths([e/2-1])])],
                       [lowered(rows, [widths([e/2-1, f/1-2])]), lowered(rows, [widths([f/1-2, e/2-2])])]]),
           ( width_error(Ms, E), assertion(E == none) )).

test(lowered_by_width_out_of_order) :-
    forall(member(Ms, [[lowered(rows, [widths([e/2-3])]), lowered(rows, [widths([e/2-1])])],
                       [lowered(rows, [widths([e/2-3])]), lowered(rows, [widths([e/2-3])])],
                       [lowered(rows, [widths([e/2-1])]), lowered(rows, [widths([f/1-2])])],
                       [lowered(rows, [widths([e/2-1, f/1-2])]), lowered(rows, [widths([e/2-2, f/1-1])])]]),
           ( width_error(Ms, E),
             assertion(E = domain_error(ptx_lowered_methods_each_wider, _)) )),
    width_error([lowered(rows), lowered(rows, [widths([e/2-3])])], E2),
    assertion(E2 = domain_error(ptx_methods_each_once, _)),
    width_error([lowered(rows, [widths([e/2-1])]), host(swi), lowered(rows)], E3),
    assertion(E3 = domain_error(ptx_methods_each_once, _)).

test(each_once, [throws(error(domain_error(ptx_methods_each_once, _), _))]) :-
    ptx_predicate(near/4, [methods([lowered(rows), lowered(rows, [ids(7)])])]).

test(needs_a_gpu_method,
     [throws(error(domain_error(ptx_methods_with_a_gpu_method(near/4), _), _))]) :-
    ptx_predicate(near/4, [methods([host(swi)])]).

test(wam_option, [throws(error(domain_error(ptx_wam_option, stack(3)), _))]) :-
    ptx_predicate(near/4, [methods([wam([stack(3)])])]).

test(host_option, [throws(error(domain_error(ptx_host_option, steps(3)), _))]) :-
    ptx_predicate(near/4, [methods([lowered(rows), host(swi, [steps(3)])])]).

% An option the lowering does not read is refused when declared, not
% ignored: without loop(...), max_ops(2000) gave the single pass at any
% size.
test(lowered_option_without_loop,
     [throws(error(domain_error(ptx_row_option(use(loop(max_ops(2000)))), max_ops(2000)), _))]) :-
    ptx_predicate(near/4, [methods([lowered(rows, [max_ops(2000)]), host(swi)])]).

test(lowered_option_unknown, [throws(error(domain_error(ptx_row_option, max_passes(3)), _))]) :-
    ptx_predicate(near/4, [methods([lowered(rows, [loop(passes(2)), max_passes(3)])])]).

test(lowered_loop_option_unknown, [throws(error(domain_error(loop_option, max_op(9)), _))]) :-
    ptx_predicate(near/4, [methods([lowered(rows, [loop(passes(2)), loop(max_op(9))])])]).

test(walk_loop_option_unknown, [throws(error(domain_error(loop_option, max_op(9)), _))]) :-
    ptx_predicate(tree_distance/3,
                  [inputs([a-node, b-node]), outputs([dist-int]), tables([parent/2]),
                   bound(max_depth(64)), methods([parent_walk([loop(max_op(9))])])]).

test(lowered_two_schedules, [throws(error(domain_error(one_ptx_row_option(schedule), _), _))]) :-
    ptx_predicate(near/4, [methods([lowered(rows, [loop(passes(2)), loop(max_ops(9))])])]).

test(lowered_options_known) :-
    ptx_predicate(near/4, [methods([lowered(rows, [ids(7), max_depth(8), plan_work(5),
                                                   loop(max_ops(9)), loop(in_kernel), loop(trips),
                                                   list_pack(select), list_reads(all)])])]),
    ptx_predicate(near/4, [methods([lowered(rows, [loop(passes(2))])])]),
    ptx_predicate(near/4, [methods([lowered(rows, [loop(levels_per_pass(2))])])]),
    ptx_predicate(near/4, [methods([lowered(rows, [loop(max_ops(9)), loop(host_passes)])])]).

test(params_still_frozen, [throws(error(domain_error(first_slice_params(frozen), _), _))]) :-
    ptx_predicate(near/4, [params(learnable)]).

test(generic_export_points_to_the_plan,
     [throws(error(domain_error(ptx_named_builder(use(ptx_predicate_plan/5)), near/4), _))]) :-
    ptx_predicate(near/4, []),
    ptx_predicate_export(near/4, _).

:- end_tests(ptx_predicate_declaration).

:- begin_tests(ptx_predicate_plan).

% The method's own schedule holds over the plan's, both ways round; each
% list is checked by itself first ([dot] on #4613).
walk_export(Own, Options, Export) :-
    read_file('examples/ptx_rows/tree_walk.pl', P0),
    append(P0, [(:- ptx_predicate(walk_distance/3, [methods([lowered(rows, Own)])]))], P),
    ptx_predicate_plan(walk_distance/3, P, [root(1), parent(2, 1), parent(3, 2)], Options, Plan),
    Plan.methods = [M],
    Export = M.export.

test(own_fixed_schedule_over_the_plans_limit) :-
    walk_export([loop(passes(3))], [loop(max_ops(1000)), plan_work(20000)], E),
    assertion(\+ get_dict(budget, E, _)),
    assertion(E.loop.passes == 3).

test(own_limit_over_the_plans_fixed_schedule) :-
    walk_export([loop(max_ops(1000))], [loop(passes(3))], E),
    assertion(E.budget.max_ops == 1000),
    assertion(E.budget.ops =< 1000).

test(plan_options_checked_though_shadowed, [throws(error(domain_error(max_ops, 0), _))]) :-
    walk_export([loop(passes(3))], [loop(max_ops(0))], _).

test(plan_options_two_schedules, [throws(error(domain_error(one_ptx_row_option(schedule), _), _))]) :-
    walk_export([], [loop(passes(3)), loop(levels_per_pass(8))], _).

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


test(parity_check_only) :-
    % The program declares tree_distance/3 as named; planning the
    % addendum's generic row predicate with the same flag is refused.
    near_program(P0),
    append(P0, [(:- ptx_named(near/4))], P),
    decl_tree(F),
    catch(ptx_predicate_plan(near/4, P, F, [], _), error(E, _), true),
    assertion(E = ptx_no_gpu_method(near/4, [_-"parity_check_only(named_method)"])).

:- end_tests(ptx_predicate_plan).

% tree_distance/3 on the method list (note section 4): the named kernel,
% then the parent walk, then SWI.

td_decl(Methods, (:- ptx_predicate(tree_distance/3,
                                   [inputs([a-node, b-node]), outputs([dist-int]),
                                    tables([parent/2]), bound(max_depth(1))|Methods]))).

td_plan(Methods, Facts, Plan) :-
    td_decl(Methods, D),
    ptx_predicate_plan(tree_distance/3, [D], Facts, [], Plan).

td_refused(Methods, Facts, Formal) :-
    catch(( td_plan(Methods, Facts, _), Formal = none ), error(Formal, _), true).

:- begin_tests(ptx_tree_distance_plan).

test(default_methods) :-
    % Nodes 4 to 7 are deeper than the bound 1: the walk has rows to take,
    % bounded by the tree's depth (3).
    decl_tree(F),
    td_plan([], F, P),
    statuses(P, Ss),
    assertion(Ss == ["named(builder)"-available, "parent_walk([])"-available,
                     "host(swi)"-available]),
    assertion(P.ids == 7), assertion(P.max_depth == 1),
    assertion(P.tree_depth == 3), assertion(P.deep_nodes == 4),
    P.methods = [N, W, _],
    assertion(N.parents == [0, 1, 1, 2, 2, 3, 6]),
    assertion(W.max_depth == 3),
    assertion(W.export.ids == 7).

test(no_deep_node_skips_the_walk) :-
    td_plan([], [root(1), parent(2, 1), parent(3, 1)], P),
    statuses(P, Ss),
    assertion(Ss == ["named(builder)"-available,
                     "parent_walk([])"-skipped, "host(swi)"-available]),
    P.methods = [_, W, _],
    assertion(W.reason == "no_node_past(max_depth(1))").

test(parent_zero_is_the_root) :-
    % tree_distance_decl.pl's form: parent(1, 0) and no root/1 fact.
    td_plan([], [parent(1, 0), parent(2, 1), parent(3, 2)], P),
    assertion(P.deep_nodes == 1),
    once(sub_string(P.walk.facts, _, _, _, "root(1)")).

test(ids_not_root_first) :-
    % Node 2 is the root: #4498's kernels read root-first IDs, the walk
    % does not.
    td_plan([], [root(2), parent(1, 2), parent(3, 1)], P),
    statuses(P, Ss),
    assertion(Ss == ["named(builder)"-skipped, "parent_walk([])"-available,
                     "host(swi)"-available]).

test(walk_bound_and_loop) :-
    decl_tree(F),
    td_plan([methods([named(builder), parent_walk([max_depth(2), loop(passes(2))]),
                      host(swi, [inference_limit(500)])])], F, P),
    P.methods = [_, W, H],
    assertion(W.max_depth == 2),
    assertion(H.inference_limit == 500).

test(bound_from_the_options,
     [setup(ptx_predicate:retractall(declared(tree_distance/3, _)))]) :-
    % No declaration (the stored one, from an earlier test, is cleared).
    decl_tree(F),
    ptx_predicate_plan(tree_distance/3, [], F, [max_depth(2)], P),
    assertion(P.max_depth == 2),
    assertion(P.deep_nodes == 1).

test(bound_disagrees, [throws(error(domain_error(ptx_named_bound_agrees(_, _), max_depth(2)), _))]) :-
    td_decl([], D),
    decl_tree(F),
    ptx_predicate_plan(tree_distance/3, [D], F, [max_depth(2)], _).

test(invalid_tree_refused) :-
    td_refused([], [root(1), parent(2, 1), parent(2, 3), parent(3, 1)], E),
    assertion(E = ptx_load_check_failed(_, two_parents(2, _))).

test(bsearch_not_on_the_list) :-
    decl_tree(F),
    td_refused([methods([named(bsearch), host(swi)])], F, E),
    assertion(E = domain_error(ptx_named_lowering_on_method_list(_), bsearch)).

test(host_last) :-
    decl_tree(F),
    td_refused([methods([host(swi), named(builder)])], F, E),
    assertion(E = domain_error(ptx_method_host_last, _)).

test(each_once) :-
    decl_tree(F),
    td_refused([methods([named(builder), named(ancestry)])], F, E),
    assertion(E = domain_error(ptx_methods_each_once, _)).

test(no_gpu_method) :-
    % Root-first IDs fail and the walk is not listed: nothing on the GPU.
    td_refused([methods([named(builder), host(swi)])], [root(2), parent(1, 2)], E),
    assertion(E = ptx_no_gpu_method(tree_distance/3, ["named(builder)"-_])).

:- end_tests(ptx_tree_distance_plan).

% ---------------------------------------------------------------------------
% Host rows: a batch answers as row by row does, and loads the facts once.

:- begin_tests(ptx_row_oracle_rows).
:- use_module('../src/unifyweaver/targets/ptx_row_oracle').

modules_made(N) :-
    gensym(ptx_row_oracle_m, A),
    atom_concat(ptx_row_oracle_m, D, A),
    atom_number(D, N).

test(as_row_by_row_with_one_load) :-
    near_program(P0),
    findall((H :- G, G), ( between(1, 14, I), J is I - 1, atom_concat(twice_, I, N), H =.. [N, X],
                           atom_concat(twice_, J, N1), G =.. [N1, X] ), Long),
    append([P0, [(twice_0(X0) :- X0 > 0)|Long],
            [(up(A, B, D) :- parent(A, _), ( A < 7 -> true ; twice_14(A) ), tree_distance(A, B, D))]], P),
    decl_tree(F),
    % in turn: answered, no answer, a bad ID, 2^14 calls, the first again
    Rows = [[4, 5], [1, 4], [9, 5], [7, 4], [4, 5]],
    Options = [ids(7), mode([+, +, -]), inference_limit(100000)],
    maplist(ptx_row_oracle(up/3, P, F, Options), Rows, Each),
    modules_made(N0),
    ptx_row_oracle_rows(up/3, P, F, Options, Rows, All),
    modules_made(N1),
    assertion(All == [ok([2]), fail, bad(1), incomplete, ok([2])]),
    assertion(All == Each),
    assertion(N1 =:= N0 + 2).          % one for the facts, one for this count

:- end_tests(ptx_row_oracle_rows).
