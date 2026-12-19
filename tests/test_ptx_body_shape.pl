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

td_decls([ptx_table(parent/2, [key([1])]),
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
% padded ancestor rows: 65 x 65 at max_depth 64.
test(shared_is_quadratic) :-
    td_decls(Ds),
    td_report([mode(tree_distance(+, +, -))|Ds], tree_distance/3, R),
    callee_clauses(R, shared/3, shared(+, +, -), [clause(1, _, Ls)]),
    Ls == [aggregate(count, slots(4225),
                     [call(anc/2, inline, enum(65)), call(anc/2, inline, test)]),
           bind(var)].

test(anc_is_a_bounded_walk) :-
    td_decls(Ds),
    td_report([mode(tree_distance(+, +, -))|Ds], tree_distance/3, R),
    memberchk(callee(anc/2, anc(+, -), enum(65), walk(enumerate(65)), _), R.callees),
    memberchk(callee(anc/2, anc(+, +), test, walk(test(64)), _), R.callees),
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
    R.obligations == [load_check(at_most_one(parent/2, key([1])))].

% With named methods, the generic lowering is a parity check (section 4).
test(named_is_parity_check) :-
    td_decls(Ds),
    td_report([mode(tree_distance(+, +, -)), ptx_named(tree_distance/3)|Ds],
              tree_distance/3, R),
    R.verdict == lowerable,
    R.role == parity_check.

test(no_bound_refused) :-
    td_report([mode(tree_distance(+, +, -)), ptx_table(parent/2, [key([1])])],
              tree_distance/3, R),
    refused(R, unbounded(anc/2), host).

% Without the key, a node may have several parents: depth/2 and shared/3
% still aggregate, but anc/2's step fans out.
test(no_parent_key_refused) :-
    td_report([mode(tree_distance(+, +, -)), ptx_bound(anc/2, max_depth(64))],
              tree_distance/3, R),
    refused(R, unbounded(anc/2, fanout(parent/2)), host).

test(no_mode_refused) :-
    td_decls(Ds),
    td_report(Ds, tree_distance/3, R),
    refused(R, no_mode(tree_distance/3), none).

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
    refused(R, nondeterministic(anc/2), wam).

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

:- end_tests(ptx_body_shape_accepted).
