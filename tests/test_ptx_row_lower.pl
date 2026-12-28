% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% test_ptx_row_lower.pl - slices 2 to 4 of
% docs/proposals/PTX_PREDICATE_BODIES.md: the load checks the classifier
% lists run when the facts load (ptx_fact_load.pl), the tree check of
% `:- ptx_tree/2` (slice 3), bounded recursion unrolled to its bound,
% aggregates read one slot per proof (slice 4), and
% the row lowering refuses what it can't compile (ptx_row_lower.pl).
% Parity of the compiled kernels with SWI is in tests/test_ptx_rows.py.
%
%   swipl -q -g run_tests -t halt tests/test_ptx_row_lower.pl

:- use_module(library(plunit)).
:- use_module('../src/unifyweaver/targets/ptx_body_shape').
:- use_module('../src/unifyweaver/targets/ptx_fact_load').
:- use_module('../src/unifyweaver/targets/ptx_row_lower').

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

% The tree_distance/3 report, whose obligations valid_tree/0 states.
td_report(P, R) :-
    near_program(P0),
    append(P0, [(:- mode(tree_distance(+, +, -)))], P),
    ptx_body_shape(tree_distance/3, P, R).

load_fails(P, R, Facts, What) :-
    catch(( ptx_load_facts(R, P, Facts, _), What = loaded ),
          error(ptx_load_check_failed(What, _), _), true).

lower_refusal(PI, P, Facts, Opts, Why) :-
    catch(( ptx_row_lower(PI, P, Facts, Opts, _), Why = lowered ),
          error(E, _),
          ( E = ptx_row_refused(Why) -> true
          ; E = ptx_load_check_failed(W, _) -> Why = load(W)
          ; Why = E )).

:- begin_tests(ptx_fact_load).

test(valid_tree_loads) :-
    td_report(P, R),
    decl_tree(T),
    ptx_load_facts(R, P, T, L),
    L.checked == [load_check(at_most_one(parent/2, key([1]))),
                  load_check(at_most_one(root/1, key([1]))),
                  load_check(disjoint_keys(root/1, parent/2))],
    memberchk(parent/2-Rows, L.tables),
    length(Rows, 6).

% valid_tree/0's three conditions, each its own refusal.
test(two_parents_refused) :-
    td_report(P, R), decl_tree(T),
    load_fails(P, R, [parent(3, 2)|T], W),
    W == load_check(at_most_one(parent/2, key([1]))).

test(two_root_facts_refused) :-
    td_report(P, R), decl_tree(T),
    load_fails(P, R, [root(1)|T], W),
    W == load_check(at_most_one(root/1, key([1]))).

test(root_with_parent_refused) :-
    td_report(P, R), decl_tree(T),
    load_fails(P, R, [root(5)|T], W),
    W == load_check(disjoint_keys(root/1, parent/2)).

test(witness) :-
    td_report(P, R), decl_tree(T),
    catch(ptx_load_facts(R, P, [parent(3, 2)|T], _),
          error(ptx_load_check_failed(_, Wit), _), true),
    Wit = too_many([3], Fs),
    msort(Fs, [parent(3, 1), parent(3, 2)]).

test(max_answers) :-
    P = [(:- mode(liked(+, -))), (:- ptx_table(likes/2, [max_answers(2)])),
         (liked(X, C) :- aggregate_all(count, likes(X, _), C))],
    ptx_body_shape(liked/2, P, R),
    R.obligations == [load_check(at_most_answers(2, likes/2, key([1])))],
    ptx_load_facts(R, P, [likes(1, 2), likes(1, 3), likes(2, 1)], _),
    load_fails(P, R, [likes(1, 2), likes(1, 3), likes(1, 4)], W),
    W == load_check(at_most_answers(2, likes/2, key([1]))).

test(static_facts_count) :-
    td_report(P0, R), decl_tree(T),
    append(P0, [parent(4, 3)], P),
    load_fails(P, R, T, W),
    W == load_check(at_most_one(parent/2, key([1]))).

test(fact_for_a_rule_refused) :-
    td_report(P, R), decl_tree(T),
    load_fails(P, R, [node(9)|T], W),
    W == not_a_table(node/1).

test(not_ground_refused) :-
    td_report(P, R), decl_tree(T),
    load_fails(P, R, [parent(9, _)|T], W),
    W = not_ground(_).

test(not_exact_refused) :-
    td_report(P, R), decl_tree(T),
    load_fails(P, R, [parent(16777217, 1)|T], W),
    W = not_exact(parent(16777217, 1)).

:- end_tests(ptx_fact_load).

:- begin_tests(ptx_row_lower).

test(near_lowers) :-
    near_program(P), decl_tree(T),
    ptx_row_lower(near/4, P, T, [], E),
    E.inputs == [in_1, in_2, in_3, p1_out3, prior_ok],
    E.outputs == [out_4, bad],
    E.ids == 7,                         % the tree's node count
    E.id_inputs == [1, 2],
    [Prior] = E.priors,
    Prior.predicate == "tree_distance/3",
    Prior.in_positions == [1, 2],
    Prior.data.parents == [0, 1, 1, 2, 2, 3, 6],
    Prior.data.max_depth == 64,
    length(E.checked, 3).

% [dot] on #4515: a failed load check stops the lowering.
test(load_check_runs_before_lowering) :-
    near_program(P), decl_tree(T),
    lower_refusal(near/4, P, [parent(5, 3)|T], [], Why),
    Why == load(load_check(at_most_one(parent/2, key([1])))).

test(classifier_refusal_passes_through) :-
    near_program(P0), decl_tree(T),
    exclude(==((:- ptx_named(tree_distance/3))), P0, P1),
    exclude(==((:- ptx_bound(anc/2, max_depth(64)))), P1, P),
    lower_refusal(near/4, P, T, [], Why),
    Why = classifier(refused(unbounded(anc/2), tier(host))).

% Without its named method, tree_distance/3 is inlined: its recursions
% unroll (slice 3) and depth/2 and shared/3 are aggregates (slice 4). The
% ancestors' IDs come from parent/2's second column, so it must be
% declared to hold IDs; without that the walk's keys are refused.
generic_near(K, P) :-
    near_program(P0),
    exclude(==((:- ptx_named(tree_distance/3))), P0, P1),
    exclude(==((:- ptx_bound(anc/2, max_depth(64)))), P1, P2),
    exclude(==((:- ptx_table(parent/2, [key([1])]))), P2, P3),
    append(P3, [(:- ptx_table(parent/2, [key([1]), ids([2])])),
                (:- ptx_bound(anc/2, max_depth(K)))], P).

test(generic_tree_distance_needs_id_column) :-
    near_program(P0), decl_tree(T),
    exclude(==((:- ptx_named(tree_distance/3))), P0, P),
    lower_refusal(near/4, P, T, [ids(7)], Why),
    Why == key_not_a_declared_id_input(root/1, 1).

test(generic_tree_distance_lowers) :-
    generic_near(3, P), decl_tree(T),
    ptx_row_lower(near/4, P, T, [ids(7)], E),
    E.priors == [],
    E.inputs == [in_1, in_2, in_3],
    length(E.case.ops, NOps), NOps > 1000.

% Inside an aggregate: a table with several facts per key is read one
% slot per fact (a present table and a column table per slot).
test(scan_slots) :-
    P = [(:- mode(liked(+, -))), (:- ptx_id_inputs(liked/2, [1])),
         (:- ptx_id_domain(3)), (:- ptx_table(likes/2, [max_answers(2)])),
         (liked(X, C) :- aggregate_all(count, likes(X, _), C))],
    ptx_row_lower(liked/2, P, [likes(1, 2), likes(1, 3), likes(2, 1)], [], E),
    findall(N, ( member(D, E.case.decls.tables), atom_string(N, D.name) ), Ns),
    msort(Ns, Sorted),
    Sorted == [t_likes_2_k1_s1_c2, t_likes_2_k1_s1_present,
               t_likes_2_k1_s2_c2, t_likes_2_k1_s2_present].

test(named_call_in_aggregate_refused) :-
    near_program(P0), decl_tree(T),
    append(P0, [(:- mode(close(+, -))), (:- ptx_id_inputs(close/2, [1])),
                (close(A, C) :- aggregate_all(count, ( parent(A, B), tree_distance(A, B, _) ), C))],
           P),
    lower_refusal(close/2, P, T, [], Why),
    Why == named_call_in_aggregate(tree_distance/3).

test(prior_launch_must_lead) :-
    near_program(P0), decl_tree(T),
    append(P0, [(:- mode(late(+, +, -))),
                (late(A, B, D) :- A > 0, tree_distance(A, B, D))], P),
    lower_refusal(late/3, P, T, [], Why),
    Why == prior_launch_not_leading(tree_distance/3).

% Only declared ID inputs reach a key ([dot] on #4528).
test(key_not_a_declared_id) :-
    P = [(:- mode(gp(+, -))), (:- ptx_table(par/2, [key([1])])),
         (gp(X, G) :- par(X, Y), par(Y, G))],
    lower_refusal(gp/2, P, [par(2, 1), par(3, 2)], [ids(3)], Why),
    Why == key_not_a_declared_id_input(par/2, 1).

test(computed_key_refused) :-
    P = [(:- mode(gp(+, -))), (:- ptx_table(par/2, [key([1])])),
         (:- ptx_id_inputs(gp/2, [1])),
         (gp(X, G) :- par(X, Y), par(Y, G))],
    lower_refusal(gp/2, P, [par(2, 1), par(3, 2)], [ids(3)], Why),
    Why == key_not_a_declared_id_input(par/2, 1).

% The ID domain is never guessed from the facts.
test(no_id_domain) :-
    P = [(:- mode(up(+, -))), (:- ptx_table(par/2, [key([1])])),
         (:- ptx_id_inputs(up/2, [1])), (up(X, Y) :- par(X, Y))],
    lower_refusal(up/2, P, [par(2, 1), par(3, 2)], [], Why),
    Why == no_id_domain.

test(id_domains_disagree) :-
    P = [(:- mode(up(+, -))), (:- ptx_table(par/2, [key([1])])),
         (:- ptx_id_domain(4)), (:- ptx_id_inputs(up/2, [1])), (up(X, Y) :- par(X, Y))],
    lower_refusal(up/2, P, [par(2, 1), par(3, 2)], [ids(3)], Why),
    Why = id_domains_disagree(_).

test(id_domain_not_exact) :-
    P = [(:- mode(up(+, -))), (:- ptx_table(par/2, [key([1])])),
         (:- ptx_id_inputs(up/2, [1])), (up(X, Y) :- par(X, Y))],
    lower_refusal(up/2, P, [par(2, 1)], [ids(16777217)], Why),
    Why == id_domain_not_exact(16777217).

test(id_input_must_be_an_input) :-
    P = [(:- mode(up(+, -))), (:- ptx_table(par/2, [key([1])])),
         (:- ptx_id_inputs(up/2, [2])), (up(X, Y) :- par(X, Y))],
    lower_refusal(up/2, P, [par(2, 1)], [ids(2)], Why),
    Why == id_input_not_an_input(up/2, 2).

test(key_outside_ids) :-
    P = [(:- mode(up(+, -))), (:- ptx_table(par/2, [key([1])])),
         (:- ptx_id_inputs(up/2, [1])), (up(X, Y) :- par(X, Y))],
    lower_refusal(up/2, P, [par(2, 1), par(3, 2)], [ids(2)], Why),
    Why = key_outside_ids(par/2, par(3, 2), 2).

test(lookup_tables) :-
    P = [(:- mode(up(+, -))), (:- ptx_table(par/2, [key([1])])),
         (:- ptx_id_inputs(up/2, [1])), (up(X, Y) :- par(X, Y))],
    ptx_row_lower(up/2, P, [par(2, 1), par(3, 2)], [ids(3)], E),
    E.case.state0.tables.t_par_2_k1_present == [0, 1, 1],
    E.case.state0.tables.t_par_2_k1_c2 == [0, 1, 2].

% Slice 3: a linear recursion unrolls to its bound; the calls past it
% raise `incomplete`.
up_program(K, [(:- mode(top(+, -))), (:- ptx_id_inputs(top/2, [1])),
               (:- ptx_table(root/1, [key([1])])),
               (:- ptx_table(par/2, [key([1]), ids([2])])),
               (:- ptx_bound(top/2, max_depth(K))),
               (top(X, R) :- ( root(X) -> R = X ; par(X, P), top(P, R) ))]).

test(recursion_unrolls_to_its_bound) :-
    up_program(2, P),
    ptx_row_lower(top/2, P, [root(1), par(2, 1), par(3, 2), par(4, 3)], [ids(4)], E),
    findall(Op, ( member(Op, E.case.ops), Op.out == incomplete ), [Inc]),
    Inc.terms = [_|_],
    % three levels (0, 1, 2), each with one root test and one par read
    findall(T, ( member(Op, E.case.ops), Op.op == index_read, T = Op.table ), Reads),
    msort(Reads, Sorted),
    Sorted == [t_par_2_k1_c2, t_par_2_k1_c2, t_par_2_k1_c2,
               t_par_2_k1_present, t_par_2_k1_present, t_par_2_k1_present,
               t_root_1_k1_present, t_root_1_k1_present, t_root_1_k1_present].

test(bound_zero_is_one_level) :-
    up_program(0, P),
    ptx_row_lower(top/2, P, [root(1), par(2, 1)], [ids(2)], E),
    findall(x, ( member(Op, E.case.ops), Op.op == index_read ), Rs),
    length(Rs, 3).

test(unbounded_recursion_refused) :-
    up_program(2, P0),
    exclude(==((:- ptx_bound(top/2, max_depth(2)))), P0, P),
    lower_refusal(top/2, P, [root(1), par(2, 1)], [ids(2)], Why),
    Why = classifier(refused(unbounded(top/2), tier(host))).

test(nonlinear_recursion_refused) :-
    P = [(:- mode(two(+, -))), (:- ptx_id_inputs(two/2, [1])),
         (:- ptx_table(par/2, [key([1]), ids([2])])),
         (:- ptx_bound(two/2, max_depth(3))),
         (two(X, N) :- ( par(X, Y) -> two(Y, A), two(Y, B), N is A + B ; N = 1 ))],
    lower_refusal(two/2, P, [par(2, 1)], [ids(2)], Why),
    Why = classifier(refused(nonlinear_recursion(two/2), tier(array))).

test(id_column_checked) :-
    up_program(2, P),
    lower_refusal(top/2, P, [root(1), par(2, 1), par(3, 9)], [ids(3)], Why),
    Why == id_column_outside_ids(par/2, par(3, 9), 3).

% Ops with the same inputs share one wire, though each op is built as a
% fresh anonymous dict ([dot] on #4531): X's ID check runs once for both
% lookups.
test(identical_ops_share_a_wire) :-
    P = [(:- mode(both(+, -))), (:- ptx_id_inputs(both/2, [1])),
         (:- ptx_table(a/2, [key([1])])), (:- ptx_table(b/2, [key([1])])),
         (both(X, Y) :- a(X, U), b(X, V), Y is U + V)],
    ptx_row_lower(both/2, P, [a(1, 5), b(1, 7), b(2, 1)], [ids(2)], E),
    findall(Op, ( member(Op, E.case.ops), Op.op == boolean,
                  Op.expr.op == and, Op.expr.args = [G|_], is_dict(G),
                  G.op == ge ), Checks),
    length(Checks, 1).

% Note §9 ([dot] on b3dc2b5): candidates differ in their vector of
% levels per pass, one per declared bound, not only in the largest bound.
test(budget_candidates_by_levels_vector) :-
    BKs = [a/1-64, b/1-11],
    ptx_row_lower:pass_candidates(BKs, Ps),
    memberchk(11, Ps), memberchk(12, Ps), memberchk(13, Ps), \+ memberchk(14, Ps),
    last(Ps, 65),
    ptx_row_lower:budget_levels(11, BKs, [6, 2]),
    ptx_row_lower:budget_levels(12, BKs, [6, 1]),
    findall(V, ( member(P, Ps), ptx_row_lower:budget_levels(P, BKs, V) ), Vs),
    sort(Vs, Sorted), length(Vs, N), length(Sorted, N),
    % every P left out has the levels of the candidate before it
    forall(( between(2, 65, Q), \+ memberchk(Q, Ps) ),
           ( findall(C, ( member(C, Ps), C < Q ), Before), last(Before, C0),
             ptx_row_lower:budget_levels(Q, BKs, VQ),
             ptx_row_lower:budget_levels(C0, BKs, VQ) )).

test(budget_candidates_walk) :-
    ptx_row_lower:pass_candidates(['depth_of/2'-64, 'walk/5'-64], Ps),
    Ps == [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 17, 22, 33, 65],
    ptx_row_lower:pass_candidates([p/1-0], []).

% [dot] on 88fc26c: a scratch body (discarded) counts towards the work but
% never proves too_large; the ID-status fixpoint compiles under the mark.
test(plan_scratch_skips_size_check) :-
    flag(ptx_row_plan_work, _, 0),
    setup_call_cleanup(
        nb_setval(ptx_row_plan, plan(5, 1000)),
        ( b_setval(ptx_row_scratch, false),
          catch(ptx_row_lower:plan_tick(op(10)), E1, true),
          E1 == ptx_row_plan_stop(too_large),
          ptx_row_lower:plan_scratch(ptx_row_lower:plan_tick(op(10))),
          catch(ptx_row_lower:plan_tick(op(10)), E2, true),
          E2 == ptx_row_plan_stop(too_large),
          flag(ptx_row_plan_work, Wk, Wk), Wk =:= 3 ),
        nb_delete(ptx_row_plan)).

test(site_positions_compiles_under_the_mark) :-
    once(( clause(ptx_row_lower:site_positions_(_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _), B),
           sub_term(S, B), compound(S), S = plan_scratch(G), compound(G), functor(G, site_body, _) )).

test(budget_option_errors, [error(domain_error(loop_option_with_max_ops, passes(2)), _)]) :-
    ptx_row_lower:budget_option([loop(max_ops(10)), loop(passes(2))], _).

test(budget_option_default_work) :-
    ptx_row_lower:budget_option([loop(max_ops(10))], budget(10, 200)),
    ptx_row_lower:budget_option([], none).

% ptx_row_lower/5 refuses an option it does not read, a value it does not
% take, and a second schedule in the same list ([dot] on #4613).
source_error(Options, E) :-
    catch(( ptx_row_lower:ptx_row_source(Options), E = none ), error(E, _), true).

test(row_source_refusals) :-
    forall(member(Os-E, [ [max_ops(9)]-domain_error(ptx_row_option(use(loop(max_ops(9)))), max_ops(9)),
                          [trips]-domain_error(ptx_row_option(use(loop(trips))), trips),
                          [bounds(off)]-domain_error(ptx_row_option, bounds(off)),
                          [loop(passes(2)), loop(max_op(9))]-domain_error(loop_option, max_op(9)),
                          [loop(passes(0))]-domain_error(loop_option, passes(0)),
                          [loop(max_ops(x))]-domain_error(max_ops, x),
                          [plan_work(0)]-domain_error(plan_work, 0),
                          [max_depth(-1)]-type_error(nonneg, -1),
                          [max_depth(a)]-type_error(nonneg, a),
                          [list_reads(some)]-domain_error(list_reads, [some]),
                          [_]-instantiation_error,
                          [ids(_)]-instantiation_error,
                          [loop(passes(_))]-instantiation_error,
                          [loop(_)]-instantiation_error ]),
           ( source_error(Os, Got), assertion(Got == E) )).

test(row_source_one_value_per_setting) :-
    forall(member(S-A-B, [ schedule-loop(passes(2))-loop(levels_per_pass(3)),
                           schedule-loop(max_ops(9))-loop(passes(2)),
                           schedule-loop(levels_per_pass(3))-loop(max_ops(9)),
                           schedule-loop(passes(2))-loop(passes(3)),
                           max_depth-max_depth(3)-max_depth(9),
                           plan_work-plan_work(5)-plan_work(6),
                           list_pack-list_pack(store)-list_pack(select),
                           list_reads-list_reads(all)-list_reads(guarded) ]),
           ( source_error([A, ids(4), B], Got),
             assertion(Got = domain_error(one_ptx_row_option(S), [_, _])),
             source_error([A, ids(4), A], Same),
             assertion(Same == none) )),
    source_error([ids(4), max_depth(0), plan_work(5), loop(max_ops(9)), loop(in_kernel),
                  loop(trips), list_pack(select), list_reads(all)], none),
    source_error([loop(max_ops(9)), loop(host_passes)], none),
    source_error([loop(levels_per_pass(3)), loop(in_kernel)], none).

test(row_options_own_setting_holds) :-
    forall(member(Own-Plan-Want,
                  [ [loop(passes(2))]-[loop(max_ops(9)), plan_work(5), loop(host_passes)]
                        -[loop(passes(2))],
                    [loop(max_ops(9))]-[loop(passes(2))]-[loop(max_ops(9))],
                    [loop(max_ops(9))]-[loop(max_ops(7)), plan_work(5), loop(host_passes)]
                        -[loop(max_ops(9)), loop(host_passes)],
                    [loop(max_ops(9))]-[plan_work(5), loop(trips)]
                        -[loop(max_ops(9)), plan_work(5), loop(trips)],
                    [loop(in_kernel)]-[loop(levels_per_pass(3))]
                        -[loop(in_kernel), loop(levels_per_pass(3))],
                    [list_pack(store), max_depth(3)]-[list_pack(select), max_depth(9), ids(4)]
                        -[list_pack(store), max_depth(3), ids(4)],
                    []-[loop(passes(2)), ids(4)]-[loop(passes(2)), ids(4)] ]),
           ( ptx_row_lower:ptx_row_options(Own, Plan, Got), assertion(Got == Want) )).

test(row_options_shadowed_value_still_checked, [error(domain_error(max_ops, 0))]) :-
    ptx_row_lower:ptx_row_options([loop(passes(2))], [loop(max_ops(0))], _).

test(row_options_shadowed_pair_still_checked,
     [error(domain_error(one_ptx_row_option(list_pack), _))]) :-
    ptx_row_lower:ptx_row_options([list_pack(store)], [list_pack(store), list_pack(select)], _).

% max_depth(K) is the bound of the named tree_distance/3 launch, and only
% for a predicate that makes one: a named declaration it never calls does
% not count, and its own recursion's bound is ptx_bound/2.
test(max_depth_needs_a_prior_launch) :-
    Rec = [(:- mode(up(+, -))), (:- ptx_id_inputs(up/2, [1])),
           (:- ptx_table(par/2, [key([1]), ids([2])])),
           (:- ptx_table(root/1, [key([1])])), (:- ptx_bound(up/2, max_depth(3))),
           (up(X, D) :- ( root(X) -> D = 0 ; par(X, Y), up(Y, D0), D is D0 + 1 ))],
    F = [root(1), par(2, 1), par(3, 2)],
    E = domain_error(ptx_max_depth_of_a_prior_launch(use(ptx_bound/2)), max_depth(8)),
    lower_refusal(up/2, Rec, F, [ids(3)], lowered),
    lower_refusal(up/2, Rec, F, [ids(3), max_depth(8)], W1),
    assertion(W1 == E),
    lower_refusal(up/2, [(:- ptx_named(other/3))|Rec], F, [ids(3), max_depth(8)], W2),
    assertion(W2 == E),
    near_program(P),
    decl_tree(T),
    ptx_row_lower(near/4, P, T, [max_depth(8)], X),
    X.priors = [Prior],
    assertion(Prior.data.max_depth == 8).

% Note §11.4: in_kernel picks its body like host passes (default
% passes(2)), and with trips it adds the trips output; trips alone is an
% error; both leave the options budget_option/2 sees. Note §11.10: under
% max_ops the in-kernel loop is the default; host_passes keeps host
% passes and needs max_ops.
test(in_kernel_option) :-
    ptx_row_lower:in_kernel_option([loop(in_kernel)], in_kernel(false, explicit), [loop(passes(2))]),
    ptx_row_lower:in_kernel_option([loop(in_kernel), loop(trips), loop(max_ops(9))],
                                   in_kernel(true, explicit), [loop(max_ops(9))]),
    ptx_row_lower:in_kernel_option([loop(levels_per_pass(3)), loop(in_kernel)],
                                   in_kernel(false, explicit), [loop(levels_per_pass(3))]),
    ptx_row_lower:in_kernel_option([ids(4)], none, [ids(4)]),
    ptx_row_lower:in_kernel_option([loop(passes(3))], none, [loop(passes(3))]),
    ptx_row_lower:in_kernel_option([loop(levels_per_pass(3))], none, [loop(levels_per_pass(3))]).

test(in_kernel_default_under_max_ops) :-
    ptx_row_lower:in_kernel_option([loop(max_ops(9))], in_kernel(false, default), [loop(max_ops(9))]),
    ptx_row_lower:in_kernel_option([loop(trips), loop(max_ops(9))],
                                   in_kernel(true, default), [loop(max_ops(9))]),
    ptx_row_lower:in_kernel_option([loop(max_ops(9)), loop(host_passes), plan_work(5)],
                                   none, [loop(max_ops(9)), plan_work(5)]).

test(in_kernel_trips_alone, [error(domain_error(loop_trips_without_in_kernel, loop(trips)), _)]) :-
    ptx_row_lower:in_kernel_option([loop(trips)], _, _).

test(in_kernel_trips_with_host_passes, [error(domain_error(loop_trips_without_in_kernel, loop(trips)), _)]) :-
    ptx_row_lower:in_kernel_option([loop(max_ops(9)), loop(host_passes), loop(trips)], _, _).

test(in_kernel_with_host_passes, [error(domain_error(loop_mode, [in_kernel, host_passes]), _)]) :-
    ptx_row_lower:in_kernel_option([loop(max_ops(9)), loop(host_passes), loop(in_kernel)], _, _).

test(host_passes_needs_max_ops, [error(domain_error(loop_host_passes_without_max_ops, loop(host_passes)), _)]) :-
    ptx_row_lower:in_kernel_option([loop(host_passes)], _, _).

test(host_passes_with_fixed_passes, [error(domain_error(loop_host_passes_without_max_ops, loop(host_passes)), _)]) :-
    ptx_row_lower:in_kernel_option([loop(passes(2)), loop(host_passes)], _, _).

% The trip counter is f32 (§11.2): T at most 2^24. A synthetic pass export
% with one resumed site of bound K at one level per pass needs T = K + 1,
% so no trip runs here. Past 2^24 the default falls back to host passes
% (no loop.in_kernel); loop(in_kernel), or trips under the default, is
% refused.
synthetic_pass_export(K, _{loop:_{passes:null, levels_per_pass:1,
                                  sites:[_{predicate:"anc/2", resumed:true, bound:K,
                                           levels_per_pass:1}]}}).

test(in_kernel_trips_at_the_bound) :-
    K is 2^24 - 1,
    synthetic_pass_export(K, E0),
    ptx_row_lower:in_kernel_export(in_kernel(false, default), E0, E1),
    assertion(E1.loop.in_kernel.max_trips =:= 2^24),
    ptx_row_lower:in_kernel_export(in_kernel(false, explicit), E0, E2),
    assertion(E2.loop.in_kernel.max_trips =:= 2^24).

test(in_kernel_trips_past_the_bound_default) :-
    K is 2^24,
    synthetic_pass_export(K, E0),
    ptx_row_lower:in_kernel_export(in_kernel(false, default), E0, E),
    assertion(E == E0).

test(in_kernel_trips_past_the_bound_explicit,
     [error(ptx_row_refused(in_kernel_trips(max_trips(T), most(16777216))), _)]) :-
    K is 2^24,
    T is K + 1,
    synthetic_pass_export(K, E0),
    ptx_row_lower:in_kernel_export(in_kernel(false, explicit), E0, _).

test(in_kernel_trips_past_the_bound_default_trips,
     [error(ptx_row_refused(in_kernel_trips(_, _)), _)]) :-
    K is 2^24,
    synthetic_pass_export(K, E0),
    ptx_row_lower:in_kernel_export(in_kernel(true, default), E0, _).

% Note §10.5: a count as the addend after the recursive call. Its cap
% comes from the classifier; the lowering checks the slots it emits.
count_site_program(P) :-
    P = [(:- ptx_table(root/1, [key([1])])),
         (:- ptx_table(parent/2, [key([1]), ids([2])])),
         (:- ptx_disjoint(root/1, parent/2)),
         (:- ptx_tree(root/1, parent/2)),
         (:- ptx_table(fans/2, [max_answers(3)])),
         (:- mode(fan_addend(+, -))), (:- ptx_id_inputs(fan_addend/2, [1])),
         (:- ptx_bound(fa/2, max_depth(4))),
         (fan_addend(X, D) :- fa(X, D)),
         (fa(X, D) :- ( root(X) -> D = 0
                      ; parent(X, P1), aggregate_all(count, fans(X, _), C),
                        fa(P1, D0), D is D0 + C ))].

count_site_facts([root(1), parent(2, 1), parent(3, 2), fans(2, 1), fans(2, 2), fans(2, 3)]).

test(count_addend_cap) :-
    count_site_program(P), count_site_facts(F),
    ptx_row_lower(fan_addend/2, P, F, [loop(passes(2))], E),
    E.loop.sites = [S],
    S.resumed == true,
    S.count_caps == [3].

% [dot]: a planner cap below the slots the lowering emits is refused.
test(count_cap_mismatch_refused,
     [setup(assertz(ptx_row_lower:count_cap_test_offset(-1))),
      cleanup(retractall(ptx_row_lower:count_cap_test_offset(_)))]) :-
    count_site_program(P), count_site_facts(F),
    lower_refusal(fan_addend/2, P, F, [loop(passes(2))], Why),
    Why == count_range_mismatch(cap(2), slots(3)).

% [dot]: a fourth fact for a key whose cap is three fails the load check.
test(count_cap_load_check) :-
    count_site_program(P), count_site_facts(F0),
    append(F0, [fans(2, 4)], F),
    catch(( ptx_row_lower(fan_addend/2, P, F, [loop(passes(2))], _), What = lowered ),
          error(ptx_load_check_failed(What0, _), _), What = What0),
    What \== lowered.

% Findall design-space note §5A: a sum as the addend, its template's range
% from the loaded column (with 0), its slots from the classifier.
sum_site_program(P) :-
    count_site_program(P0),
    once(append(Pre, [_, _, _, _, _], P0)),
    append(Pre, [(:- mode(fan_sum(+, -))), (:- ptx_id_inputs(fan_sum/2, [1])),
                 (:- ptx_bound(fs/2, max_depth(4))),
                 (fan_sum(X, D) :- fs(X, D)),
                 (fs(X, D) :- ( root(X) -> D = 0
                              ; parent(X, P1), aggregate_all(sum(W), fans(X, W), S),
                                fs(P1, D0), D is D0 - S ))], P).

test(sum_addend_range) :-
    sum_site_program(P), count_site_facts(F),
    ptx_row_lower(fan_sum/2, P, F, [loop(passes(2))], E),
    E.loop.sites = [S],
    S.resumed == true,
    \+ get_dict(count_caps, S, _),
    S.addend_ranges = [R],
    R.op == sum, R.slots == 3, R.template == [0, 3], R.range == [0, 9].

% [dot]: an underestimated slot count, and a template range narrower than
% the slots the lowering emits, are refused.
test(sum_cap_mismatch_refused,
     [setup(assertz(ptx_row_lower:count_cap_test_offset(-1))),
      cleanup(retractall(ptx_row_lower:count_cap_test_offset(_)))]) :-
    sum_site_program(P), count_site_facts(F),
    lower_refusal(fan_sum/2, P, F, [loop(passes(2))], Why),
    Why == count_range_mismatch(cap(2), slots(3)).

test(sum_template_mismatch_refused,
     [setup(assertz(ptx_row_lower:agg_range_test_shrink(1))),
      cleanup(retractall(ptx_row_lower:agg_range_test_shrink(_)))]) :-
    sum_site_program(P), count_site_facts(F),
    lower_refusal(fan_sum/2, P, F, [loop(passes(2))], Why),
    Why = agg_range_mismatch(sum, range(0, 2), slot(_, 3)).

% The interval of a wire from its ops: a masked table read is the table's
% range with 0; an affine weighs its terms by sign; an input is the grid.
test(op_interval) :-
    St = st{ops:[_{op:index_read, 'table':t1, index:i, out:v1},
                 _{op:boolean, expr:x, out:b1},
                 _{op:reglu, gate:b1, val:v1, out:v2},
                 _{op:affine, bias:1, terms:[_{w: -2, x:v2}, _{w:1, x:in1}], out:v3},
                 _{op:mystery, out:v4}],
            wires:[w(b1, 0, 1), w(in1, 0, 1), w(v4, 0, 1)], tables:[t(t1, [3, -4], -4, 3)]},
    ptx_row_lower:ops_by_out(St, A),
    ptx_row_lower:op_interval(v2, A, St, I2), I2 == -4-3,
    ptx_row_lower:op_interval(in1, A, St, I1), I1 == -16777216-16777216,
    ptx_row_lower:op_interval(v3, A, St, I3), I3 == -16777221-16777225,
    % [dot]: an unknown producer gets the grid, not its narrow declared range.
    ptx_row_lower:op_interval(v4, A, St, I4), I4 == -16777216-16777216.

% [dot]: the marker's operation must be the aggregate's.
test(agg_op_mismatch_refused) :-
    catch(( ptx_row_lower:agg_range_check(agg(max, none, 0-3, 0-3), sum, [], st{}), R = ok ),
          error(ptx_row_refused(Why), _), R = Why),
    R == agg_range_mismatch(planned(max), lowered(sum)).

% Note section 10.7: one list_store per slot, at the number of proofs before it;
% the element columns are outputs with no wire. The select form has none.
list_program([(:- ptx_id_domain(2)), (:- ptx_table(r/2, [max_answers(3)])),
              (:- mode(rs(+, -))), (:- ptx_id_inputs(rs/2, [1])),
              (:- ptx_list_output(rs/2, 2, max_length(2))),
              (rs(X, L) :- findall(Y, r(X, Y), L))]).
list_facts([r(1, 5), r(1, 0), r(1, 5), r(2, 7)]).

test(list_store_ops) :-
    list_program(P), list_facts(F),
    ptx_row_lower(rs/2, P, F, [], E),
    findall(At-V, ( member(Op, E.case.ops), Op.op == list_store,
                    Op.list == out_2, At = Op.at, V = Op.value ), Stores),
    length(Stores, 3),
    Stores = [0-_|_],
    E.outputs == [out_2_len, out_2_e1, out_2_e2, bad],
    [D] = E.case.decls.lists,
    D.name == out_2, D.length == out_2_len, D.elements == [out_2_e1, out_2_e2],
    \+ ( member(W, E.case.decls.wires), W.name == out_2_e1 ).

% Note section 10.8: a read folds over the slots. The index is compared
% with each slot's position, never computed with; the stores stay as they
% are, and a list that stays in the clause has none.
test(list_read_ops) :-
    Rows = [r(1, 5), r(1, 0), r(1, 5), r(2, 7)],
    Head = [(:- ptx_id_domain(2)), (:- ptx_table(r/2, [max_answers(3)])),
            (:- mode(rn(+, +, -))), (:- ptx_id_inputs(rn/3, [1]))],
    append(Head, [(rn(X, I, Y) :- findall(Z, r(X, Z), L), nth1(I, L, Y))], P),
    ptx_row_lower(rn/3, P, Rows, [], E),
    \+ ( member(Op, E.case.ops), Op.op == list_store ),
    \+ get_dict(lists, E.case.decls, _),
    E.lists == [],
    findall(Op, ( member(Op, E.case.ops), sub_term(T, Op), T == in_2 ), Uses),
    length(Uses, 3),
    forall(member(Op, Uses), ( Op.op == boolean, Op.expr.op == and )).

% Note section 10.10: one test an item for a filter's count, whose goal has
% the item's value and its existence in one op; a list inside the other's is
% gone over for each of its items, and counted against max_items(N).
test(list_items_ops) :-
    Rows = [r(1, 5), r(1, 0), r(1, 5), r(2, 7)],
    Head = [(:- ptx_id_domain(2)), (:- ptx_table(r/2, [max_answers(3)])),
            (:- mode(rn(+, +, -))), (:- ptx_id_inputs(rn/3, [1]))],
    append(Head, [(rn(X, I, N) :- findall(Z, r(X, Z), L), aggregate_all(count, member(I, L), N))], P),
    ptx_row_lower(rn/3, P, Rows, [], E),
    findall(Op, ( member(Op, E.case.ops), sub_term(T, Op), T == in_2 ), Uses),
    length(Uses, 3).

test(list_items_past_limit,
     [error(ptx_row_refused(list_items_past_limit(16, max_items(15))), _)]) :-
    P = [(:- ptx_id_domain(2)), (:- ptx_table(r/2, [max_answers(3)])),
         (:- mode(rn(+, -))), (:- ptx_id_inputs(rn/2, [1])),
         (rn(X, N) :- findall(Z, r(X, Z), L),
                      aggregate_all(count, ( member(A, L), member(B, L), A < B ), N))],
    ptx_row_lower(rn/2, P, [r(1, 5)], [max_items(16)], _),
    ptx_row_lower(rn/2, P, [r(1, 5)], [max_items(15)], _).

% Note section 10.14: a written list costs no op by itself, only what reads it:
% a comparison an item, their number, whether that is over 0, and the failure.
% Its length is known here.
test(written_list_ops) :-
    P = [(:- mode(w(+, -))), (w(K, N) :- L = [1, 2, 3], memberchk(K, L), length(L, N))],
    ptx_row_lower(w/2, P, [], [], E),
    findall(Op, ( member(Op, E.case.ops), Op.op == boolean, get_dict(op, Op.expr, eq) ), Eqs), length(Eqs, 3),
    length(E.case.ops, 11).                 % fail, bad, incomplete and two for N's column

% Note section 10.9: one store per pair, both fields under one guard, and the
% second block of columns after the first.
test(list_store_pairs) :-
    P = [(:- ptx_id_domain(2)), (:- ptx_table(r/3, [max_answers(3)])),
         (:- mode(rs(+, -))), (:- ptx_id_inputs(rs/2, [1])),
         (:- ptx_list_output(rs/2, 2, max_length(2))),
         (rs(X, L) :- findall(Y-7, r(X, Y, _), L))],
    ptx_row_lower(rs/2, P, [r(1, 5, 0), r(1, 0, 0), r(1, 5, 0), r(2, 7, 0)], [], E),
    findall(Op, ( member(Op, E.case.ops), Op.op == list_store ), Stores),
    length(Stores, 3),
    forall(member(Op, Stores), ( Op.values = [_, 7], \+ get_dict(value, Op, _) )),
    E.outputs == [out_2_len, out_2_f1_e1, out_2_f1_e2, out_2_f2_e1, out_2_f2_e2, bad],
    [D] = E.case.decls.lists, D.fields == 2,
    [Ls] = E.lists, Ls.fields == 2, Ls.functor == "-", Ls.max_length == 2.

% [dot] on #4612: a list's positions and length are at most its slots, so
% they are exact up to 2^24 slots; one more is refused, never rounded.
test(list_positions_exact) :-
    ptx_row_lower:list_positions_exact(0),
    ptx_row_lower:list_positions_exact(16777216),
    catch(( ptx_row_lower:list_positions_exact(16777217), W = none ),
          error(ptx_row_refused(W), _), true),
    W == list_positions_past_exact_range(16777217).

% length/2 at a constant negative length: an op past the exact range.
test(list_negative_length) :-
    P = [(:- ptx_id_domain(2)), (:- ptx_table(r/2, [max_answers(3)])),
         (:- mode(rn(+, -))), (:- ptx_id_inputs(rn/2, [1])),
         (rn(X, 1) :- findall(Z, r(X, Z), L), length(L, -1))],
    ptx_row_lower(rn/2, P, [r(1, 5), r(1, 0)], [], E),
    member(Op, E.case.ops), Op.op == affine, Op.bias == 0,
    [T1, T2] = Op.terms, T1.w == -16777216, T2.w == -1, T1.x == T2.x, !.

test(list_pack_option) :-
    list_program(P), list_facts(F),
    ptx_row_lower(rs/2, P, F, [list_pack(select)], E),
    \+ ( member(Op, E.case.ops), Op.op == list_store ),
    \+ get_dict(lists, E.case.decls, _),
    E.outputs == [out_2_len, out_2_e1, out_2_e2, bad],
    catch(( ptx_row_lower(rs/2, P, F, [list_pack(sorted)], _), R = none ),
          error(R, _), true),
    R == domain_error(list_pack, [sorted]).

:- end_tests(ptx_row_lower).

% The tree check of `:- ptx_tree(root/1, parent/2)` (slice 3): the
% addendum's valid_tree/0 as a load check.
tree_check(Facts, Witness) :-
    findall(root/1-Rs, ( findall(F, ( member(F, Facts), F = root(_) ), Rs) ), T1),
    findall(parent/2-Ps, ( findall(F, ( member(F, Facts), F = parent(_, _) ), Ps) ), T2),
    append(T1, T2, Tables),
    catch(( ptx_check_obligations([load_check(tree(root/1, parent/2))], Tables),
            Witness = ok ),
          error(ptx_load_check_failed(_, Witness), _), true).

:- begin_tests(ptx_tree_check).

test(valid) :-
    decl_tree(T), tree_check(T, W), W == ok.

test(no_root) :-
    tree_check([parent(2, 1)], W), W == roots([]).

test(two_roots) :-
    tree_check([root(1), root(2), parent(3, 1)], W), W == roots([1, 2]).

% [dot] on #4531: a duplicate root fact is two root facts, not one root.
test(duplicate_root_fact) :-
    tree_check([root(1), root(1), parent(2, 1)], W), W == roots([1, 1]).

test(root_has_parent) :-
    tree_check([root(1), parent(1, 2), parent(2, 1)], W),
    W == root_has_parent(parent(1, 2)).

test(two_parents) :-
    tree_check([root(1), parent(2, 1), parent(3, 1), parent(3, 2)], W),
    W = two_parents(3, _).

test(own_parent) :-
    tree_check([root(1), parent(2, 2)], W), W == own_parent(parent(2, 2)).

test(not_a_node) :-
    tree_check([root(1), parent(2, 1), parent(3, 5)], W), W == not_a_node(parent(3, 5)).

test(cycle) :-
    tree_check([root(1), parent(2, 1), parent(3, 4), parent(4, 5), parent(5, 3),
                parent(6, 3)], W),
    W == cycle([3, 4, 5]).

test(not_dense) :-
    tree_check([root(1), parent(2, 1), parent(5, 2)], W), W == not_dense(5).

:- end_tests(ptx_tree_check).
