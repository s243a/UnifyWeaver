:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
:- use_module(library(plunit)).
:- use_module(tree_distance_phases).
:- use_module('../../src/unifyweaver/targets/wam_circuit_ancestry',
              [anc_forest_from_parents/2, anc_spec_dist/4]).

:- begin_tests(tree_distance_phases).

% Exhaust all topologically numbered single-rooted trees up to 6 nodes.
test(all_small_trees) :-
    findall(Count,
            ( between(1, 6, N),
              parent_choices(2, N, Rest), Parents = [0|Rest],
              anc_forest_from_parents(Parents, Forest),
              prepare_tree(Parents, Tree),
              forall((between(1, N, A), between(1, N, B)),
                     check_pair(Forest, Tree, A, B)),
              Count is N*N
            ), Counts),
    length(Counts, 154),
    sum_list(Counts, 5039).

test(near_top_of_declared_range) :-
    % Two length-499 arms from root 1. The leaves are 500 and 999.
    numlist(1, 499, Left),
    numlist(501, 998, Right),
    append([[0], Left, [1], Right], Parents),
    prepare_tree(Parents, Tree),
    anc_forest_from_parents(Parents, Forest),
    check_pair(Forest, Tree, 500, 999),
    distance_code(Tree, 500, 999, Code),
    decode_distance(Code, value(998)),
    Pairs = [500-999, 999-500],
    distance_batch(Tree, integer, Pairs, [998, 998]),
    distance_batch(Tree, decoded, Pairs, [value(998), value(998)]),
    distance_batch(Tree, single_decoded, Pairs, [value(998), value(998)]).

test(unknown_id, [error(existence_error(tree_node, 3))]) :-
    prepare_tree([0, 1], Tree), distance_code(Tree, 1, 3, _).
test(none_is_not_a_node, [error(existence_error(tree_node, 0))]) :-
    prepare_tree([0, 1], Tree), distance_code(Tree, 0, 1, _).
test(multiple_roots, [error(domain_error(single_rooted_tree, [0, 0]))]) :-
    prepare_tree([0, 0], _).
test(range_guard, [error(domain_error(tree_distance_range, 500))]) :-
    numlist(0, 500, Parents), prepare_tree(Parents, _).

test(one_component_corruption_is_refused) :-
    prepare_tree([0, 1, 1], Tree),
    distance_code(Tree, 2, 3, [_|Tail]),
    % Replace only the mod-7 phase of distance 2 with the mod-7 phase of 0.
    decode_distance([1.0-0.0|Tail], refused(_)).

test(ordered_batches_and_reuse) :-
    Parents = [0, 1, 2, 2, 4],
    prepare_tree(Parents, Tree),
    anc_forest_from_parents(Parents, Forest),
    Pairs = [1-1, 3-5, 5-3, 2-5, 1-4, 3-5, 5-5],
    maplist(spec_pair(Forest), Pairs, Expected),
    distance_batch(Tree, integer, Pairs, Integers),
    assertion(Integers == Expected),
    distance_batch(Tree, phase, Pairs, Codes),
    maplist(decode_distance, Codes, Values),
    maplist(wrap_value, Expected, Values),
    distance_batch(Tree, decoded, Pairs, Decoded),
    assertion(Decoded == Values),
    distance_batch(Tree, integer, [5-1], [3]),
    distance_batch(Tree, decoded, Pairs, Again),
    assertion(Again == Decoded).

spec_pair(Forest, A-B, D) :- anc_spec_dist(Forest, A, B, D).
wrap_value(D, value(D)).

test(missing_ids_keep_their_slots,
     [forall(member(Mode, [integer, single_phase, single_decoded, phase, decoded]))]) :-
    prepare_tree([0, 1], Tree),
    distance_batch(Tree, Mode, [], []),
    distance_batch(Tree, Mode, [1-2], [Good]),
    distance_batch(Tree, Mode, [0-2, 1-2, 2-3, 1-2], Results),
    assertion(Results == [error(existence_error(tree_node, 0)), Good,
                          error(existence_error(tree_node, 3)), Good]).

test(phase_path_uses_codes_and_preserves_refusals) :-
    % A fixture with unusable scalar depths and one damaged mod-7 pair.
    % A scalar-then-encode shortcut cannot pass this test.
    prepare_tree([0, 1], tree(2, rows(row(_, _, Root, R), row(_, _, Child, C)))),
    Child = [_|Tail],
    Broken = [0.0-0.0|Tail],
    Tree = tree(3, rows(row([1], unused, Root, R), row([1,2], unused, Broken, C),
                        row([1,3], unused, Child, C))),
    Pairs = [1-3, 1-2, 3-1],
    distance_batch(Tree, phase, Pairs, Codes),
    maplist(decode_distance, Codes, Expected),
    assertion(Expected == [value(1), refused(small_radius(7)), value(1)]),
    distance_batch(Tree, decoded, Pairs, Results),
    assertion(Results == Expected),
    distance_batch(Tree, single_decoded, Pairs, [value(1), value(1), value(1)]).

test(single_period_grid) :-
    forall(between(0, 999, D),
           ( phase_at(1001, D, Pair), decode_single([Pair], value(D)) )),
    phase_at(1001, 1000, Spare),
    decode_single([Spare], refused(out_of_grid(1000))).

test(snapping_and_adjacent_bin) :-
    % Start with sibling distance 2. A quarter-bin offset still snaps to 2.
    prepare_tree([0, 1, 1], Tree),
    distance_batch(Tree, single_decoded, [2-3], [value(2)]),
    distance_code(Tree, 2, 3, [_|Tail]),
    phase_at(1001, 2.25, Small),
    decode_single([Small], value(2)),
    phase_at(7, 2.25, Small7),
    decode_distance([Small7|Tail], value(2)),
    % One whole bin changes the unchecked value, but disagrees with mod 17.
    phase_at(1001, 3, Adjacent),
    decode_single([Adjacent], value(3)),
    phase_at(7, 3, Adjacent7),
    decode_distance([Adjacent7|Tail], refused(check_mismatch(_))).

phase_at(Period, Level, C-S) :-
    Angle is 2 * pi * Level / Period,
    C is cos(Angle), S is sin(Angle).

parent_choices(I, N, []) :- I > N, !.
parent_choices(I, N, [P|Ps]) :-
    J is I - 1, between(1, J, P),
    Next is I + 1, parent_choices(Next, N, Ps).

check_pair(Forest, Tree, A, B) :-
    anc_spec_dist(Forest, A, B, Exact),
    distance_integer(Tree, A, B, Exact),
    distance_code(Tree, A, B, Code),
    decode_distance(Code, value(Exact)),
    distance_batch(Tree, single_decoded, [A-B], [value(Exact)]),
    tree_distance_phases:dnc_encode(tree_distance_phases, dist, Exact, Expected),
    maplist(close_pair, Code, Expected).

close_pair(C-S, EC-ES) :-
    abs(C - EC) < 1.0e-12,
    abs(S - ES) < 1.0e-12.

:- end_tests(tree_distance_phases).
