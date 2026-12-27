% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% test_ptx_body_shape.pl - the body-shape classifier of
% docs/proposals/PTX_PREDICATE_BODIES.md section 6, slice 1
% (src/unifyweaver/targets/ptx_body_shape.pl). The tests compare labels;
% no code is generated.
%
%   swipl -q -g run_tests -t halt tests/test_ptx_body_shape.pl

:- use_module(library(plunit)).
:- use_module('../src/unifyweaver/targets/ptx_body_shape').

definition_file(F) :-
    source_file(definition_file(_), Here),
    file_directory_name(Here, Dir),
    atom_concat(Dir, '/../examples/ptx_tree_distance/tree_distance_definition.pl', F).

% The addendum's tree_distance definition, read from the example file,
% plus Directives (directive bodies).
td_report(Directives, PI, R) :-
    definition_file(F),
    ptx_body_shape_file(F, Directives, PI, R).

% What valid_tree/0 checks when the tree is loaded: one root fact, one
% parent fact per node, and the root has no parent.
td_decls([ptx_table(root/1, [key([1])]),
          ptx_table(parent/2, [key([1])]),
          ptx_disjoint(root/1, parent/2),
          ptx_bound(anc/2, max_depth(64))]).

% Program = the definition file's clauses + Extra (clauses or directives).
td_program(Extra, Program) :-
    definition_file(F),
    ptx_body_shape:read_program(F, Terms),
    td_decls(Ds),
    findall((:- D), member(D, Ds), DTs),
    append([Terms, DTs, Extra], Program).

near_clause((near(A, B, K, T) :-
                 tree_distance(A, B, D),
                 ( D =< K -> T = 1 ; T = 0 ))).

refused(R, Reason, Tier) :- R.verdict == refused(Reason, tier(Tier)).

clause_labels(R, I, Labels) :- memberchk(clause(I, shapes(_), Labels), R.clauses).

callee_clauses(R, PI, Mode, Cs) :- memberchk(callee(PI, Mode, _, _, Cs), R.callees).

:- begin_tests(ptx_body_shape_tree_distance).

test(lowerable) :-
    td_decls(Ds),
    td_report([mode(tree_distance(+, +, -))|Ds], tree_distance/3, R),
    R.verdict == lowerable,
    R.determinism == det(single_clause),
    R.role == production,
    R.shapes == [s1, s2, s4, s5, s6],
    clause_labels(R, 1, Ls),
    Ls == [call(node/1, inline, test), call(node/1, inline, test),
           call(depth/2, inline, det), call(depth/2, inline, det),
           call(shared/3, inline, det), arith([affine]), bind(var)].

% Section 5: the generic shared/3 compares every pair of slots of two
% padded ancestor rows: 65 x 65 at max_depth 64. Inside the count, the
% all-bound anc(B, X) counts its proofs, so it is an enumeration too.
test(shared_is_quadratic) :-
    td_decls(Ds),
    td_report([mode(tree_distance(+, +, -))|Ds], tree_distance/3, R),
    callee_clauses(R, shared/3, shared(+, +, -), [clause(1, _, Ls)]),
    Ls == [aggregate(count, slots(4225),
                     [call(anc/2, inline, enum(65)), call(anc/2, inline, enum(65))]),
           bind(var)].

test(anc_is_a_bounded_walk) :-
    td_decls(Ds),
    td_report([mode(tree_distance(+, +, -))|Ds], tree_distance/3, R),
    memberchk(callee(anc/2, anc(+, -), enum(65), walk(enumerate(65)), _), R.callees),
    memberchk(callee(anc/2, anc(+, +), enum(65), walk(enumerate(65)), _), R.callees),
    callee_clauses(R, anc/2, anc(+, -), [_, clause(2, shapes([s1, s4]), L2)]),
    L2 == [lookup(parent/2, key([1])), recursive_call(anc/2), bind(var)].

% depth/2 depends on one node, shared/3 on a pair (section 5).
test(materialize_hints) :-
    td_decls(Ds),
    td_report([mode(tree_distance(+, +, -))|Ds], tree_distance/3, R),
    R.hints == [materialize(depth/2), padded_rows(anc/2, max(65))].

test(obligations) :-
    td_decls(Ds),
    td_report([mode(tree_distance(+, +, -))|Ds], tree_distance/3, R),
    R.obligations == [load_check(at_most_one(parent/2, key([1]))),
                      load_check(at_most_one(root/1, key([1]))),
                      load_check(disjoint_keys(root/1, parent/2))].

% With named methods, the generic lowering is a parity check (section 4).
test(named_is_parity_check) :-
    td_decls(Ds),
    td_report([mode(tree_distance(+, +, -)), ptx_named(tree_distance/3)|Ds],
              tree_distance/3, R),
    R.verdict == lowerable,
    R.role == parity_check.

test(no_bound_refused) :-
    td_decls(Ds),
    exclude(==(ptx_bound(anc/2, max_depth(64))), Ds, Ds1),
    td_report([mode(tree_distance(+, +, -))|Ds1], tree_distance/3, R),
    refused(R, unbounded(anc/2), host).

% Without the key, a node may have several parents: depth/2 and shared/3
% still aggregate, but anc/2's step fans out.
test(no_parent_key_refused) :-
    td_decls(Ds),
    exclude(==(ptx_table(parent/2, [key([1])])), Ds, Ds1),
    td_report([mode(tree_distance(+, +, -))|Ds1], tree_distance/3, R),
    refused(R, unbounded(anc/2, fanout(parent/2)), host).

% Inside shared/3's count, anc/2 and node/1 count proofs, so a second
% root fact for the same node would count twice: without a key on
% root/1 the count has no bound.
test(no_root_key_refused) :-
    td_decls(Ds),
    exclude(==(ptx_table(root/1, [key([1])])), Ds, Ds1),
    td_report([mode(tree_distance(+, +, -))|Ds1], tree_distance/3, R),
    refused(R, unbounded(root/1), host).

% Without the disjoint keys, a node that is a root and has a parent has two
% proofs of node/1, so anc/2 enumerates up to 2 x 65.
test(no_disjoint_doubles_the_count) :-
    td_decls(Ds),
    exclude(==(ptx_disjoint(root/1, parent/2)), Ds, Ds1),
    td_report([mode(tree_distance(+, +, -))|Ds1], tree_distance/3, R),
    R.verdict == lowerable,
    callee_clauses(R, shared/3, shared(+, +, -), [clause(1, _, [aggregate(count, slots(16900), _)|_])]).

test(no_mode_refused) :-
    td_decls(Ds),
    td_report(Ds, tree_distance/3, R),
    refused(R, no_mode(tree_distance/3), none).

% Outside an aggregate, the same all-bound anc/2 is a yes/no walk.
test(anc_as_a_test) :-
    td_program([(:- mode(is_anc(+, +, -))),
                (is_anc(A, B, T) :- ( anc(A, B) -> T = 1 ; T = 0 ))], P),
    ptx_body_shape(is_anc/3, P, R),
    R.verdict == lowerable,
    clause_labels(R, 1, [if_then_else([call(anc/2, inline, test)], _, _), bind(var)]),
    memberchk(callee(anc/2, anc(+, +), test, walk(test(64)), _), R.callees).

:- end_tests(ptx_body_shape_tree_distance).

:- begin_tests(ptx_body_shape_near).

test(near_with_named_tree_distance) :-
    near_clause(C),
    td_program([(:- mode(near(+, +, +, -))), (:- ptx_named(tree_distance/3)), C], P),
    ptx_body_shape(near/4, P, R),
    R.verdict == lowerable,
    R.determinism == det(single_clause),
    R.shapes == [s2, s3, s6],
    clause_labels(R, 1, Ls),
    Ls == [call(tree_distance/3, prior_launch),
           if_then_else([compare(=<, [])], [bind(const)], [bind(const)]),
           bind(var)],
    memberchk(callee(tree_distance/3, tree_distance(+, +, -), named, prior_launch, []),
              R.callees).

test(near_inlined) :-
    near_clause(C),
    td_program([(:- mode(near(+, +, +, -))), C], P),
    ptx_body_shape(near/4, P, R),
    R.verdict == lowerable,
    clause_labels(R, 1, [call(tree_distance/3, inline, det)|_]),
    memberchk(callee(tree_distance/3, tree_distance(+, +, -), det, single_clause, _),
              R.callees),
    R.shapes == [s1, s2, s3, s4, s5, s6].

% Only the declared mode counts: near/4 with T as an input is a test.
test(near_as_test) :-
    near_clause(C),
    td_program([(:- mode(near(+, +, +, +))), (:- ptx_named(tree_distance/3)), C], P),
    ptx_body_shape(near/4, P, R),
    R.verdict == lowerable,
    R.determinism == test.

:- end_tests(ptx_body_shape_near).

:- begin_tests(ptx_body_shape_refused).

test(overlapping_clauses) :-
    ptx_body_shape(grade/2,
        [ (:- mode(grade(+, -))),
          (grade(S, pass)  :- S >= 50),
          (grade(S, merit) :- S >= 70) ], R),
    refused(R, overlapping_clauses(grade/2, 1-2), wam).

% Overlapping clauses inside an aggregate are a bounded enumeration.
test(overlapping_inside_aggregate) :-
    ptx_body_shape(grades/2,
        [ (:- mode(grades(+, -))),
          (grades(S, N) :- aggregate_all(count, grade(S, _), N)),
          (grade(S, pass)  :- S >= 50),
          (grade(S, merit) :- S >= 70) ], R),
    R.verdict == lowerable,
    clause_labels(R, 1, [aggregate(count, slots(2), [call(grade/2, inline, enum(2))]), bind(var)]).

test(unbounded_descendants) :-
    ptx_body_shape(count_desc/2,
        [ (:- mode(count_desc(+, -))),
          (:- ptx_table(child/2, [])),
          (count_desc(X, N) :- aggregate_all(count, desc(X, _), N)),
          (desc(X, D) :- child(X, D)),
          (desc(X, D) :- child(X, C), desc(C, D)) ], R),
    refused(R, unbounded(desc/2), host),
    R.clauses = [clause(1, refused(_, unbounded(desc/2)))].

% A depth bound is not enough when each step fans out.
test(unbounded_descendants_with_depth_bound) :-
    ptx_body_shape(count_desc/2,
        [ (:- mode(count_desc(+, -))),
          (:- ptx_table(child/2, [])),
          (:- ptx_bound(desc/2, max_depth(64))),
          (count_desc(X, N) :- aggregate_all(count, desc(X, _), N)),
          (desc(X, D) :- child(X, D)),
          (desc(X, D) :- child(X, C), desc(C, D)) ], R),
    refused(R, unbounded(desc/2, fanout(child/2)), host).

test(mod) :-
    ptx_body_shape(parity/2,
        [ (:- mode(parity(+, -))), (parity(X, P) :- P is X mod 2) ], R),
    refused(R, no_primitive(mod), host).

test(integer_division) :-
    ptx_body_shape(half/2,
        [ (:- mode(half(+, -))), (half(X, H) :- H is X // 2) ], R),
    refused(R, no_primitive(//), host).

test(enumeration_outside_aggregate) :-
    td_program([(:- mode(some_anc(+, -))), (some_anc(X, A) :- anc(X, A))], P),
    ptx_body_shape(some_anc/2, P, R),
    refused(R, nondeterministic(anc/2), wam).

test(enumeration_in_condition) :-
    td_program([(:- mode(has_anc(+, -))),
                (has_anc(X, T) :- ( anc(X, A), A > 3 -> T = 1 ; T = 0 ))], P),
    ptx_body_shape(has_anc/2, P, R),
    R.verdict == lowerable.                   % a search for the first (note 10.11)

% Note 10.11: the first of several answers. Two clauses that overlap, and a
% table with several facts a key.
search_program(Clause, Extra, P) :-
    append([(:- mode(p(+, -))), (:- ptx_table(hop/3, [max_answers(5)])),
            two(_, 1), two(_, 5), (big(X) :- two(X, Y), Y > 3), Clause], Extra, P).

test(first_of_several, [forall(member(Clause-Slots, [
        (p(X, Y) :- once(( hop(X, Y, D), D > 3 )))-6,
        (p(X, N) :- ( hop(X, Y, D), D > 3 -> N = Y ; N = 0 ))-6,
        (p(X, X) :- \+ ( hop(X, _, D), D > 3 ))-6,
        (p(X, X) :- once(( hop(X, Y, _), hop(Y, _, D), D > 3 )))-31,
        (p(X, X) :- once(( hop(X, Y, _), hop(Y, _, _), Y > 3 )))-11,
        (p(X, X) :- once(hop(X, Y, Y)))-6,
        (p(X, X) :- once(( two(X, Y), Y > 3 )))-2,
        (p(X, X) :- big(X))-3,
        (p(X, X) :- \+ big(X))-3]))]) :-
    search_program(Clause, [], P),
    ptx_body_shape(p/2, P, R),
    R.verdict == lowerable,
    R.item_slots == Slots.

test(one_answer_is_no_search, [forall(member(Clause, [
        (p(X, X) :- hop(X, _, _)),
        (p(X, X) :- \+ hop(X, _, _)),
        (p(X, X) :- two(X, _)),
        (p(X, Y) :- once(hop(X, Y, _))),
        (p(X, N) :- ( hop(X, Y, _) -> N = Y ; N = 0 )),
        (p(X, Y) :- once(far(X, Y))),          % no declared bound: one slot is read
        (p(X, N) :- aggregate_all(count, ( hop(X, _, D), D > 3 ), N))]))]) :-
    search_program(Clause, [(:- ptx_table(far/2, []))], P),
    ptx_body_shape(p/2, P, R),
    R.verdict == lowerable,
    R.item_slots == none.

test(search_refused, [forall(member(Clause-Why, [
        (p(X, Y) :- hop(X, Y, D), D > 3)-nondeterministic(hop/3),
        (p(X, Y) :- two(X, Y), Y > 3)-overlapping_clauses(two/2, 1-2),
        (p(X, X) :- once(( far(X, Y), Y > 3 )))-unbounded(far/2),
        (p(X, 1) :- once(( hop(X, Y, _), p(Y, _) )))-unbounded(p/2, fanout(hop/3)),
        (p(X, X) :- climb(X))-unbounded(climb/1, fanout(hop/3))]))]) :-
    search_program(Clause, [(:- ptx_table(far/2, [])), (:- ptx_bound(p/2, max_depth(2))),
                            (:- ptx_bound(climb/1, max_depth(2))),
                            (climb(X) :- hop(X, Y, _), climb(Y))], P),
    ptx_body_shape(p/2, P, R),
    R.verdict = refused(Got, _), Got == Why.

test(cut) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (p(X, Y) :- X > 0, !, Y = 1), (p(_, 0)) ], R),
    refused(R, cut, wam).

test(disjunction) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (p(X, Y) :- ( X > 0 ; X < -5 ), Y = 1) ], R),
    refused(R, disjunction, wam).

test(findall) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (p(X, L) :- findall(Y, q(X, Y), L)),
                          q(1, 2) ], R),
    refused(R, variable_length_output(findall/3), host).

test(side_effect) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (p(X, Y) :- assertz(seen(X)), Y = X) ], R),
    refused(R, side_effect(assertz/1), host).

test(float_function) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (p(X, Y) :- Y is sqrt(X)) ], R),
    refused(R, not_exact(sqrt), array).

test(compound_term) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (p(X, Y) :- Y = f(X)) ], R),
    R.verdict = refused(compound_term(f(_)), tier(wam)).

test(nonlinear_recursion) :-
    ptx_body_shape(fib/2,
        [ (:- mode(fib(+, -))), (:- ptx_bound(fib/2, max_depth(30))),
          (fib(N, N) :- N < 2),
          (fib(N, F) :- N >= 2, A is N - 1, B is N - 2,
                        fib(A, FA), fib(B, FB), F is FA + FB) ], R),
    refused(R, nonlinear_recursion(fib/2), array).

test(mutual_recursion) :-
    ptx_body_shape(even/1,
        [ (:- mode(even(+))),
          (even(0)),
          (even(N) :- N > 0, M is N - 1, odd(M)),
          (odd(N) :- N > 0, M is N - 1, even(M)) ], R),
    refused(R, mutual_recursion(even/1), wam).

test(table_axis) :-
    td_program([(:- mode(count_nodes(-))),
                (count_nodes(N) :- aggregate_all(count, parent(_, _), N))], P),
    ptx_body_shape(count_nodes/1, P, R),
    refused(R, table_axis(parent/2), array).

test(output_not_bound) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (p(X, _) :- X > 0) ], R),
    R.verdict = refused(output_not_bound(_), tier(none)).

test(unknown_predicate) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (p(X, Y) :- q(X, Y)) ], R),
    refused(R, unknown_predicate(q/2), none).

:- end_tests(ptx_body_shape_refused).

:- begin_tests(ptx_body_shape_accepted).

test(exclusive_guards) :-
    ptx_body_shape(sign/2,
        [ (:- mode(sign(+, -))),
          (sign(X, -1) :- X < 0),
          (sign(X, 0)  :- X =:= 0),
          (sign(X, 1)  :- 0 < X) ], R),
    R.verdict == lowerable,
    R.determinism == det(exclusive([guards])),
    memberchk(s3, R.shapes).

test(exclusive_heads) :-
    ptx_body_shape(step/3,
        [ (:- mode(step(+, +, -))),
          (step(0, X, X)),
          (step(1, X, Y) :- Y is X + 1) ], R),
    R.verdict == lowerable,
    R.determinism == det(exclusive([heads])).

test(exclusive_negation) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (:- ptx_table(flag/1, [])),
          (p(X, 1) :- flag(X)),
          (p(X, 0) :- \+ flag(X)) ], R),
    R.verdict == lowerable,
    R.determinism == det(exclusive([negation])),
    clause_labels(R, 2, [negation([member(flag/1, key([1]))]), bind(const)]).

% Section 2, S4: the walk to the root is deterministic once root/1 and
% parent/2 are known not to share a key.
test(depth_of_unrolls) :-
    ptx_body_shape(depth_of/2,
        [ (:- mode(depth_of(+, -))),
          (:- ptx_table(root/1, [])),
          (:- ptx_table(parent/2, [key([1])])),
          (:- ptx_disjoint(root/1, parent/2)),
          (:- ptx_bound(depth_of/2, max_depth(64))),
          (depth_of(X, 0) :- root(X)),
          (depth_of(X, D) :- parent(X, P), depth_of(P, D0), D is D0 + 1) ], R),
    R.verdict == lowerable,
    R.determinism == det(walk(unroll(64))),
    R.obligations == [load_check(at_most_one(parent/2, key([1]))),
                      load_check(disjoint_keys(root/1, parent/2))].

test(depth_of_without_disjoint_refused) :-
    ptx_body_shape(depth_of/2,
        [ (:- mode(depth_of(+, -))),
          (:- ptx_table(root/1, [])),
          (:- ptx_table(parent/2, [key([1])])),
          (:- ptx_bound(depth_of/2, max_depth(64))),
          (depth_of(X, 0) :- root(X)),
          (depth_of(X, D) :- parent(X, P), depth_of(P, D0), D is D0 + 1) ], R),
    refused(R, nondeterministic(depth_of/2), wam).

test(two_argument_key) :-
    ptx_body_shape(cost/3,
        [ (:- mode(cost(+, +, -))),
          (:- ptx_table(edge_weight/3, [key([1, 2])])),
          (cost(U, V, C) :- edge_weight(U, V, W), C is 2 * W) ], R),
    R.verdict == lowerable,
    clause_labels(R, 1, [lookup(edge_weight/3, key([1, 2])), arith([affine]), bind(var)]).

test(product_min_abs) :-
    ptx_body_shape(p/3,
        [ (:- mode(p(+, +, -))), (p(X, Y, Z) :- Z is min(X * Y, abs(X - 1))) ], R),
    R.verdict == lowerable,
    clause_labels(R, 1, [arith([affine, reglu_product, select]), bind(var)]).

test(static_facts_lookup) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (p(X, C) :- colour(X, C)),
          colour(1, 10), colour(2, 20), colour(3, 10) ], R),
    R.verdict == lowerable,
    clause_labels(R, 1, [lookup(colour/2, key([1])), bind(var)]),
    R.obligations == [].

test(static_facts_many_answers) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (p(X, Y) :- likes(X, Y)),
          likes(1, 2), likes(1, 3), likes(2, 3) ], R),
    refused(R, nondeterministic(likes/2), wam).

% [dot] on #4515: an all-bound helper call inside an aggregate counts
% proofs. With edge(a, b) and edge(a, c), SWI gives
% aggregate_all(count, hit(a), N) = 2.
test(helper_proofs_counted) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))),
          (p(X, N) :- aggregate_all(count, hit(X), N)),
          (hit(X) :- edge(X, _)),
          edge(a, b), edge(a, c) ], R),
    R.verdict == lowerable,
    clause_labels(R, 1, [aggregate(count, slots(2), [call(hit/1, inline, enum(2))]), bind(var)]),
    memberchk(callee(hit/1, hit(+), enum(2), single_clause,
                     [clause(1, shapes([s1]), [scan(edge/2, max(2))])]), R.callees).

% Outside an aggregate the same helper is a yes/no test.
test(helper_as_test) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))),
          (p(X, T) :- ( hit(X) -> T = 1 ; T = 0 )),
          (hit(X) :- edge(X, _)),
          edge(a, b), edge(a, c) ], R),
    R.verdict == lowerable,
    clause_labels(R, 1, [if_then_else([call(hit/1, inline, test)], _, _), bind(var)]).

% Duplicate facts count twice inside an aggregate.
test(duplicate_facts_counted) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))),
          (p(X, N) :- aggregate_all(count, flag(X), N)),
          flag(1), flag(1), flag(2) ], R),
    clause_labels(R, 1, [aggregate(count, slots(2), [scan(flag/1, max(2))]), bind(var)]).

% [dot] on #4515: max_answers(N) is a load check, and facts that break it
% are refused, not truncated.
test(max_answers_obligation) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (:- ptx_table(likes/2, [max_answers(4)])),
          (p(X, N) :- aggregate_all(count, likes(X, _), N)) ], R),
    R.verdict == lowerable,
    clause_labels(R, 1, [aggregate(count, slots(4), [scan(likes/2, max(4))]), bind(var)]),
    R.obligations == [load_check(at_most_answers(4, likes/2, key([1])))].

test(max_answers_exceeded) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (:- ptx_table(likes/2, [max_answers(2)])),
          (p(X, N) :- aggregate_all(count, likes(X, _), N)),
          likes(1, 2), likes(1, 3), likes(1, 4) ], R),
    refused(R, table_exceeds_declaration(likes/2, max_answers(2), 3), none).

test(key_exceeded) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (:- ptx_table(parent/2, [key([1])])),
          (p(X, Y) :- parent(X, Y)),
          parent(2, 1), parent(2, 3) ], R),
    refused(R, table_exceeds_declaration(parent/2, key([1]), 2), none).

% [dot] on #4515 (d501034): a ptx_table declaration must not hide rules.
test(declared_table_with_rules_refused) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (:- ptx_table(edge/2, [key([1])])),
          (p(X, Y) :- edge(X, Y)),
          (edge(X, Y) :- other_edge(X, Y)),
          other_edge(1, 2) ], R),
    refused(R, declared_table_has_rules(edge/2), none).

test(declared_table_with_facts_and_a_rule_refused) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (:- ptx_table(edge/2, [key([1])])),
          (p(X, Y) :- edge(X, Y)),
          edge(1, 2),
          (edge(X, Y) :- other_edge(X, Y)),
          other_edge(3, 4) ], R),
    refused(R, declared_table_has_rules(edge/2), none).

test(declared_table_with_facts_only) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (:- ptx_table(edge/2, [key([1])])),
          (p(X, Y) :- edge(X, Y)),
          edge(1, 2), edge(2, 3) ], R),
    R.verdict == lowerable,
    clause_labels(R, 1, [lookup(edge/2, key([1])), bind(var)]).

test(max_answers_invalid, [error(domain_error(positive_integer, max_answers(0)))]) :-
    ptx_body_shape(p/2, [ (:- ptx_table(likes/2, [max_answers(0)])) ], _).

test(key_invalid, [error(domain_error(key_positions_within(1, 2), key([3])))]) :-
    ptx_body_shape(p/2, [ (:- ptx_table(likes/2, [key([3])])) ], _).

test(static_facts_counted) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (p(X, N) :- aggregate_all(count, likes(X, _), N)),
          likes(1, 2), likes(1, 3), likes(2, 3) ], R),
    R.verdict == lowerable,
    clause_labels(R, 1, [aggregate(count, slots(2), [scan(likes/2, max(2))]), bind(var)]).

test(aggregate_sum) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (p(X, S) :- aggregate_all(sum(Y), likes(X, Y), S)),
          likes(1, 2), likes(1, 3) ], R),
    R.verdict == lowerable,
    clause_labels(R, 1, [aggregate(sum, slots(2), [scan(likes/2, max(2))]), bind(var)]).

% findall/3 into a head output declared as a list (note §10.4).
test(findall_list_output) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (:- ptx_list_output(p/2, 2, max_length(4))),
          (p(X, L) :- findall(Y, likes(X, Y), L)),
          likes(1, 2), likes(1, 3), likes(2, 3) ], R),
    R.verdict == lowerable,
    clause_labels(R, 1, [findall(max_length(4), slots(2), [scan(likes/2, max(2))]), bind(var)]),
    memberchk(s5, R.shapes).

test(findall_list_used_as_a_value, [true(Why == findall_list_used(2))]) :-
    ptx_body_shape(p/3,
        [ (:- mode(p(+, -, -))), (:- ptx_list_output(p/3, 2, max_length(4))),
          (p(X, L, N) :- findall(Y, likes(X, Y), L), N = L),
          likes(1, 2) ], R),
    R.verdict = refused(Why, tier(host)).

% Lists read in the row (note §10.8): a list output, and one that stays in
% its clause, which needs no declaration.
test(list_output_read) :-
    ptx_body_shape(p/3,
        [ (:- mode(p(+, -, -))), (:- ptx_list_output(p/3, 2, max_length(4))),
          (p(X, L, N) :- findall(Y, likes(X, Y), L), length(L, N)),
          likes(1, 2), likes(1, 3) ], R),
    R.verdict == lowerable,
    clause_labels(R, 1, [findall(max_length(4), slots(2), [scan(likes/2, max(2))]), list_length,
                         bind(var), bind(var)]).

test(local_list_read) :-
    ptx_body_shape(p/3,
        [ (:- mode(p(+, +, -))),
          (p(X, I, Y) :- findall(Z, likes(X, Z), L), ( nth1(I, L, Y0) -> Y = Y0 ; nth0(0, L, Y) )),
          likes(1, 2), likes(1, 3) ], R),
    R.verdict == lowerable, R.determinism = det(single_clause),
    clause_labels(R, 1, [findall(local, slots(2), [scan(likes/2, max(2))]),
                         if_then_else([list_nth(1)], [bind(var)], [list_nth(0)]), bind(var)]),
    memberchk(s5, R.shapes).

% In a callee and in an aggregate's goal, where a list output can't be.
test(local_list_in_callee) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (p(X, C) :- aggregate_all(count, ( likes(X, Y), q(Y, N), N > 1 ), C)),
          (q(X, N) :- findall(Y, likes(X, Y), L), length(L, N)),
          likes(1, 2), likes(1, 3), likes(2, 3) ], R),
    R.verdict == lowerable.

test(list_index_unbound, [true(Why == list_index_unbound(nth1/3))]) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (p(X, I) :- findall(Y, likes(X, Y), L), nth1(I, L, _)),
          likes(1, 2) ], R),
    R.verdict = refused(Why, tier(host)).

test(list_read_before_it_is_built, [true(Why == list_not_built_here(length/2))]) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (p(X, N) :- length(L, N), findall(Y, likes(X, Y), L)),
          likes(1, 2) ], R),
    R.verdict = refused(Why, tier(host)).

% The program's own length/2, a table here, is that table.
test(own_length_table) :-
    ptx_body_shape(p/2,
        [ (:- mode(p(+, -))), (:- ptx_table(length/2, [key([1])])),
          (p(Road, Km) :- length(Road, Km)) ], R),
    R.verdict == lowerable,
    clause_labels(R, 1, [lookup(length/2, key([1])), bind(var)]).

% Lists of flat terms and foldl/4 (note §10.9).
pair_fold([ (:- mode(p(+, -))),
            (p(X, T) :- findall(Y-D, hop(X, Y, D), L), foldl(add, L, 0, T)),
            (add(_-D, A0, A) :- A is A0 + D),
            hop(1, 2, 5), hop(1, 3, 4), hop(2, 3, 4) ]).

test(fold_over_pairs) :-
    pair_fold(P),
    ptx_body_shape(p/2, P, R),
    R.verdict == lowerable, R.determinism = det(single_clause),
    Step = 'add/3 on (-)/2 into integers'/4,
    clause_labels(R, 1, [findall(local, slots(2), [scan(hop/3, max(2))]),
                         list_fold(slots(2), [call(Step, inline, det)]), bind(var)]),
    memberchk(callee(Step, _, det, _, _), R.callees),
    memberchk(s5, R.shapes).

test(fold_step_two_proofs, [true(Why = fold_step_nondeterministic(_))]) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))),
                          (p(X, T) :- findall(Y, likes(X, Y), L), foldl(keep, L, 0, T)),
                          keep(_, A, A), (keep(Y, A, A) :- Y > 0), likes(1, 2) ], R),
    R.verdict = refused(Why, tier(host)).

% member/2 over a list (note §10.10): an enumeration like a table scan, in
% an aggregate's goal and below it; item_slots bounds what a row goes over.
test(member_slots) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))),
                          (p(X, N) :- findall(Y-D, hop(X, Y, D), L),
                                      aggregate_all(count, ( member(Y1-_, L), member(Y1-3, L) ), N)),
                          hop(1, 2, 3), hop(1, 3, 4), hop(2, 2, 2) ], R),
    R.verdict == lowerable,
    clause_labels(R, 1, [findall(local, slots(2), [scan(hop/3, max(2))]),
                         aggregate(count, slots(4), [list_member(each, slots(2)), list_member(each, slots(2))]),
                         bind(var)]),
    R.item_slots =:= 2 + (2 + 2*2) + 1,
    memberchk(s5, R.shapes).

test(member_in_callee_counts) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (p(X, N) :- aggregate_all(count, has(X, 3), N)),
                          (has(X, D) :- findall(D1, hop(X, _, D1), L), member(D, L)),
                          hop(1, 2, 3), hop(1, 3, 3) ], R),
    clause_labels(R, 1, [aggregate(count, slots(2), [call(has/2, inline, enum(2))]), bind(var)]),
    R.item_slots =:= (2 + 2 + 1) + 1.

% Three levels below the first, two calls at each.
test(member_slots_of_a_recursion) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (:- ptx_bound(p/2, max_depth(3))),
                          (p(X, N) :- findall(Y, hop(X, Y), L),
                                      aggregate_all(count, ( member(Y, L), p(Y, _) ), N)),
                          hop(1, 2), hop(1, 3) ], R),
    R.item_slots =:= (2 + 2 + 2 + 1) * (1 + 2 + 4 + 8).

% A declared depth of a million with five calls a level: a bound past every
% limit, not the sum itself ([dot] on #4627).
test(slots_of_a_deep_recursion) :-
    deep(5, R5), R5.item_slots >= 2**53, R5.item_slots < 2**70,
    deep(1, R1), R1.item_slots =:= (1 + 1 + 1 + 1) * 1000001.

deep(Fan, R) :-
    findall(hop(1, Y), between(1, Fan, Y), Hops),
    append([ (:- mode(p(+, -))), (:- ptx_bound(p/2, max_depth(1000000))),
             (p(X, N) :- findall(Y, hop(X, Y), L), aggregate_all(count, ( member(Y, L), p(Y, _) ), N)) ],
           Hops, P),
    ptx_body_shape(p/2, P, R).

% A variable bound in one branch only, used after it.
test(maybe_bound, [true(Why = maybe_bound(_))]) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (p(X, Y) :- ( X > 3 -> Z = 1 ; true ), Z = 2, Y = Z) ], R),
    R.verdict = refused(Why, tier(wam)).

test(failing_branch_binds) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (p(X, Y) :- ( X > 3 -> Z = 1 ; X > 1, fail ), Y = Z) ], R),
    R.verdict == lowerable.

test(no_member_no_item_slots) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (p(X, N) :- aggregate_all(count, hop(X, _), N)), hop(1, 2) ], R),
    R.item_slots == none.

test(member_alone, [true(Why == nondeterministic(member/2))]) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (p(X, Y) :- findall(Y1, hop(X, Y1), L), member(Y, L)),
                          hop(1, 2), hop(1, 3) ], R),
    R.verdict = refused(Why, tier(wam)).

% The rewritten steps: every argument spread into its fields, a variable for
% a whole pair split where it is unified, a fact kept a rule, once per use.
test(fold_program, [nondet]) :-
    P0 = [ (p(X, B) :- findall(Y-D, r(X, Y, D), L), foldl(s(X), L, 0-0, B)),
           (q(X, B) :- findall(Y-D, r(X, Y, D), L), foldl(s(1), L, 0-0, B)),
           (s(K, E, B0, B) :- B0 = _-V0, ( V0 < K -> B = E ; B = B0 )),
           s(_, 1-2, _, 0-0) ],
    ptx_list_fold:ptx_fold_program(P0, P, Taken),
    Taken == [],
    append(P0, [C1, C2], P),
    N = 's/4 on (-)/2 into (-)/2',
    C1 = (H1 :- (B01 = _, B02 = V0), ( V0 < K -> (B1 = E1, B2 = E2) ; (B1 = B01, B2 = B02) )),
    H1 =.. [N, K, E1, E2, B01, B02, B1, B2],
    C2 = (H2 :- true, true),
    H2 =.. [N, _, 1, 2, _, _, 0, 0],
    % The program given has to be the author's: these names are reserved.
    ptx_list_fold:ptx_fold_program(P, _, Taken2), Taken2 == [N].

test(fold_program_own_foldl) :-
    pair_fold(P0),
    append(P0, [foldl(_, _, A, A)], P),
    ptx_list_fold:ptx_fold_program(P, P1, Taken), P1 == P, Taken == [].

% Lists between helpers (note §10.12): a list output may come from a helper,
% whose own declaration is about the helper as a row of its own.
test(list_from_a_helper) :-
    list_helpers(p/2, [(:- ptx_list_output(p/2, 2, max_length(4))), (:- ptx_list_output(q/2, 2, max_length(1))),
                       (p(X, L) :- q(X, L)), (q(X, L) :- findall(Y, likes(X, Y), L))], R),
    R.verdict == lowerable,
    memberchk(callee(q/2, _, det, single_clause, [clause(1, _, Ls)]), R.callees),
    memberchk(findall(returned, slots(2), _), Ls).

test(list_from_a_helper_undeclared, [true(Why == variable_length_output(q/2))]) :-
    list_helpers(p/2, [(p(X, L) :- q(X, L)), (q(X, L) :- findall(Y, likes(X, Y), L))], R),
    R.verdict = refused(Why, tier(host)).

% Each call is classified for the lists it hands on: their shape and slots.
test(list_arguments, [true(Ms == [size(list(scalar), -), size(list((-)/2), -)])]) :-
    list_helpers(p/2, [(p(X, N) :- findall(Y, likes(X, Y), L), findall(Y-Z, ( likes(X, Y), likes(X, Z) ), K),
                                   size(L, A), size(K, B), N is A + B),
                       (size(L, N) :- length(L, N))], R),
    R.verdict == lowerable,
    findall(M, member(callee(size/2, M, _, _, _), R.callees), Ms0), msort(Ms0, Ms).

% Two clauses give the slots of both, and what is gone over in a helper counts:
% 2 facts in each clause's findall/3, 4 items with a call of the step each, and
% the 3 calls of q/2, size/2 and p/2.
test(list_slots_add_up, [true(S-W == slots(4)-15)]) :-
    list_helpers(p/2, [(p(X, N) :- q(X, L), size(L, N)),
                       (q(X, L) :- X > 1, findall(Y, likes(X, Y), L)),
                       (q(X, L) :- X =< 1, findall(Y, likes(X, Y), L)),
                       (size(L, N) :- foldl(tick, L, 0, N)), (tick(_, A, B) :- B is A + 1)], R),
    R.verdict == lowerable, W = R.item_slots,
    memberchk(callee(size/2, _, _, _, [clause(1, _, Ls)]), R.callees),
    memberchk(list_fold(S, _), Ls).

% So do two branches, one of them a condition's list that is let go of.
test(list_slots_of_branches, [true(S == slots(5))]) :-
    list_helpers(p/2, [(p(X, N) :- ( q(X, L), size(L, M), M > 1 -> true
                                   ; X > 1 -> findall(X, X > 2, L) ; q(X, L) ), size(L, N)),
                       (q(X, L) :- findall(Y, likes(X, Y), L)),
                       (size(L, N) :- foldl(tick, L, 0, N)), (tick(_, A, B) :- B is A + 1)], R),
    R.verdict == lowerable,
    memberchk(callee(size/2, _, _, _, [clause(1, _, Ls)]), R.callees),
    memberchk(list_fold(S, _), Ls).

% A step over a list from elsewhere gets a rewriting for each shape that the
% program builds, one that it could not take included.
test(fold_program_shapes, [true(Ns == [N1, N2])]) :-
    P0 = [ (p(X, T) :- findall(Y-D, r(X, Y, D), L), tot(L, T)),
           (q(X, T) :- findall(t(Y), r(X, Y, _), L), length(L, T)),
           (o(X, T) :- findall(Y, r(X, Y, _), L), length(L, T)),
           (tot(L, T) :- foldl(s, L, 0, T)),
           (s(_-D, A0, A) :- A is A0 + D) ],
    ptx_list_fold:ptx_fold_program(P0, P, []),
    append(P0, New, P), length(New, 2),
    N1 = 's/3 on (-)/2 into integers', N2 = 's/3 on t/1 into integers',
    findall(N, ( member((H :- _), New), functor(H, N, _) ), Ns0), msort(Ns0, Ns).

% A recursion that hands on the list it is given (note §10.13) is classified for
% that list's shape and slots, and counted at every level: 2 items, the lookup,
% the call of the next level and the level itself, four times; and before them
% the 2 facts and the call of p/2.
test(list_carried, [true(W-K == 23-walk(unroll(3)))]) :-
    list_helpers(p/2, [(:- ptx_bound(w/3, max_depth(3))), (:- ptx_table(up/2, [key([1])])),
                       (p(X, N) :- findall(Y, likes(X, Y), L), w(X, L, N)),
                       (w(X, L, N) :- ( memberchk(X, L) -> N = X ; up(X, P), w(P, L, N) ))], R),
    R.verdict == lowerable, W = R.item_slots,
    memberchk(callee(w/3, w(+, list(scalar), -), _, K, _), R.callees).

test(list_carried_elsewhere, [true(Whys == [w/4-2, w/4-3, w/4-3, w/4-2])]) :-
    findall(PI-Pos,
            ( member(Call, [w(P, K, L, N), w(P, L, L, N), w(P, L, J, N), w(P, X, K, N)]),
              copy_term(Call-[X, P, L, K, J, N], Call1-[X1, P1, L1, K1, J1, N1]),
              list_helpers(p/2, [(:- ptx_bound(w/4, max_depth(3))), (:- ptx_table(up/2, [key([1])])),
                                 (p(A, M) :- findall(Y, likes(A, Y), L2), w(A, L2, L2, M)),
                                 (w(X1, L1, K1, N1) :- ( X1 > 1 -> length(L1, N1)
                                                       ; findall(Z, likes(X1, Z), J1), up(X1, P1), Call1 ))], R),
              R.verdict = refused(list_changes_in_recursion(PI, Pos), tier(host)) ),
            Whys0),
    Whys = Whys0.

% A mode that changes on the way down is reported, not a failure without one.
test(recursion_mode_changes, [true(V = refused(mode_changes_in_recursion(w/2, [+, -], [-, -]), tier(wam)))]) :-
    ptx_body_shape(p/2, [(:- mode(p(+, -))), (:- ptx_bound(w/2, max_depth(3))), (p(X, N) :- w(X, N)),
                         (w(X, N) :- X > 3, N = 1), (w(X, N) :- X =< 3, w(_, N))], R),
    V = R.verdict.

% A list written in the program (note §10.14) is a list with a slot an item, in
% the goal that reads it, by L = [...] or as a helper's argument. Reading it is
% counted there, writing it isn't: 3 items; the call of size/2 and 3 items for
% each of its two readers; the 2 facts' items and 2 more for each. With the 2
% facts and the call of p/2 that is 19.
test(written_list, [true(W-MH-Ls == 19-size(list(scalar), -)-[written_list(local, slots(2)), findall(local, slots(2), [scan(likes/2, max(2))])])]) :-
    list_helpers(p/2, [(p(X, N) :- L = [X, 7], findall(Y, likes(X, Y), K),
                                   aggregate_all(count, member(X, [1, X, 3]), A), size([X, 1, X], B),
                                   aggregate_all(count, ( member(Z, K), member(Z, L) ), C), N is A + B + C),
                       (size(M, N) :- length(M, N), memberchk(1, M))], R),
    R.verdict == lowerable, W = R.item_slots,
    R.clauses = [clause(1, shapes(_), [L1, L2|_])], Ls = [L1, L2],
    memberchk(callee(size/2, MH, _, _, _), R.callees).

% A goal over an empty list goes over no item, but the proof before it is still
% there: the slots of what follows are the same, and so is its work (3 for the
% member, 3 * 3 for the memberchk, 3 for the length, with the call of p/2).
test(written_list_none, [true(Rs == [16-3, 16-3, 16-3, 16-3, 16-3, 16-3])]) :-
    findall(W-N, ( member(G, [X > 1, foldl(plus, [], X, _), aggregate_all(count, member(_, []), _), findall(Y, member(Y, []), _),
                              \+ member(_, []), ( member(Y, []), Y > X -> X > 1 ; true )]),
                   list_helpers(p/2, [(p(X, M) :- findall(A, ( member(A, [1, 2, 3]), G, memberchk(A, [X, 1, 2]) ), L), length(L, M))], R),
                   W = R.item_slots, R.clauses = [clause(1, shapes(_), [findall(local, slots(N), _)|_])] ), Rs).

% An empty list has the shape of the one beside it, whichever comes first.
test(written_list_shapes, [true(Ss == [(-)/2, (-)/2, scalar, empty])]) :-
    findall(S, ( member(A-B, [[]-[X-1], [X-1, 2-X]-[], []-[X], []-[]]),
                 list_helpers(p/2, [(p(X, N) :- ( X > 1 -> L = A ; L = B ), size(L, N)), (size(L, N) :- length(L, N))], R),
                 R.verdict == lowerable, memberchk(callee(size/2, size(list(S), -), _, _, _), R.callees) ), Ss).

test(written_list_refused, [true(Whys == [list_tail_open, list_item(a), list_item([]), list_item_unbound('$VAR'(2)),
                                          list_items_differ([scalar, (-)/2])])]) :-
    findall(Why, ( member(L, [[1, 2|_], [1, a], [[]], [1, _], [1, 2-3]]),
                   list_helpers(p/2, [(p(X, N) :- X > 0, length(L, N))], R),
                   R.verdict = refused(Why, tier(host)) ), Whys).

list_helpers(PI, Clauses, R) :-
    ptx_body_shape(PI, [(:- mode(p(+, -))), likes(1, 2), likes(1, 3)|Clauses], R).

test(list_output_conflicting_maxima,
     [error(domain_error(one_ptx_list_output_per_position, _))]) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (:- ptx_list_output(p/2, 2, max_length(4))),
                          (:- ptx_list_output(p/2, 2, max_length(2))),
                          (p(X, L) :- findall(Y, likes(X, Y), L)), likes(1, 2) ], _).

test(list_output_repeated_same_maximum) :-
    ptx_body_shape(p/2, [ (:- mode(p(+, -))), (:- ptx_list_output(p/2, 2, max_length(4))),
                          (:- ptx_list_output(p/2, 2, max_length(4))),
                          (p(X, L) :- findall(Y, likes(X, Y), L)), likes(1, 2) ], R),
    R.verdict == lowerable.

test(list_output_invalid, [error(domain_error(ptx_list_output, _))]) :-
    ptx_body_shape(p/2, [ (:- ptx_list_output(p/2, 3, max_length(4))) ], _).

:- end_tests(ptx_body_shape_accepted).
