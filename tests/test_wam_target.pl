:- encoding(utf8).
% Test suite for WAM target
% Usage: swipl -g run_tests -t halt tests/test_wam_target.pl

:- use_module('../src/unifyweaver/targets/wam_target').
:- use_module('../src/unifyweaver/targets/wam_text_parser', [wam_text_to_items/2]).

%% Test data (facts) - MUST BE DYNAMIC for clause/2 to work across modules
:- dynamic test_parent/2, test_grandparent/2, test_ancestor/2, test_wrap/2,
           test_alias/2, test_len/2, test_list_check/1, test_list_wrap/1,
           test_linear_fact/1, test_linear_three/1, test_linear_a/1,
           test_linear_b/1, test_linear_c/1.

test_parent(alice, bob).
test_parent(bob, charlie).

%% Grandparent rule
test_grandparent(X, Z) :- test_parent(X, Y), test_parent(Y, Z).

%% Simple forwarding rule — exercises native items for a one-goal tail call.
test_alias(X, Y) :- test_parent(X, Y).

%% Simple builtin rule — exercises native items for generic builtin_call.
test_len(L, N) :- length(L, N).

%% Non-indexed multi-clause shapes — exercises native items for linear
%  try/retry/trust chains without going through the WAM text parser.
test_linear_fact(_).
test_linear_fact(_).

test_linear_a(_).
test_linear_b(_).
test_linear_c(_).
test_linear_three(X) :- test_linear_a(X).
test_linear_three(X) :- test_linear_b(X).
test_linear_three(X) :- test_linear_c(X).

%% Recursive ancestor rule
test_ancestor(X, Y) :- test_parent(X, Y).
test_ancestor(X, Y) :- test_parent(X, Z), test_ancestor(Z, Y).

%% Rule with compound body argument — exercises put_structure
%  The body goal `test_check(pair(X, done))` has a compound argument.
:- dynamic test_check/1.
test_check(pair(_, _)).
test_wrap(X) :- test_check(pair(X, done)).

%% Rule with list body argument — exercises put_list + nested [|]/2 emit.
test_list_check([_, _]).
test_list_wrap(X) :- test_list_check([X, done]).

%% Compound head — exercises get_structure + unify_constant
:- dynamic test_color/2.
test_color(rgb(255, 0, 0), red).

%% Multi-clause body containing a findall — regression for the bug
%  where compile_clauses_fragments only emitted allocate/deallocate
%  when goal-count > 1, missing the case where a single surface goal
%  is itself a findall/aggregate that internally produces a Call.
%  Without an env frame, the post-end_aggregate continuation has no
%  saved caller cp to return to; finalise_aggregate's cp chain loops
%  back into k2 forever. See compile_single_clause_wam/3 for the
%  same logic that was previously only applied to single-clause.
:- dynamic test_multi_findall/1, test_multi_inner/1.
test_multi_inner(1).
test_multi_inner(2).
test_multi_findall('a') :- findall(_, test_multi_inner(_), _).
test_multi_findall('b') :- findall(_, test_multi_inner(_), _).
test_multi_findall('c') :- findall(_, test_multi_inner(_), _).

%% Aggregate templates with variables already bound outside the aggregate
%  (docs/reports/wam_findall_bound_template_fix.md). Only template
%  variables first seen in the aggregate are initialised with
%  `put_variable R, R` before begin_aggregate; a head argument or an
%  earlier goal's binding keeps its register.
:- dynamic test_agg_bound_var/1, test_agg_head_arg/2, test_agg_fresh/1.
test_agg_bound_var(L) :- X = a, findall(X, member(X, [a, b]), L).
test_agg_head_arg(A, L) :- findall(f(g(X), A), member(X, [1, 2]), L).
test_agg_fresh(L) :- findall(f(X, Y), member(X-Y, [1-a]), L).

%% Negation whose clause has NO permanent variables — regression for
%  R-NEG-BACKTRACK. `\+ G` lowers to ((G, !, fail) ; true) on legacy
%  targets, and that rewrite's `builtin_call !/0` cuts back to the
%  ENVIRONMENT FRAME's barrier. Nothing was ensuring the clause had a
%  frame: a single `\+` goal is one goal, `\+` is in is_builtin_goal/1
%  so goals_contain_call_or_aggregate/1 skips it, and the `!` does not
%  exist yet when the allocate test runs. The clause came out
%  frameless, and a runtime that keeps the barrier only on the frame
%  (WAM-R) fell back to dropping the topmost choice point — the wrong
%  one whenever the negated goal left one of its own.
:- dynamic test_neg_fact/1.
test_neg_fact(a).
test_neg_fact(b).
test_neg_fact(c).
:- dynamic test_neg_bare/0.
test_neg_bare :- \+ test_neg_fact(a).
%% Same, nested inside a conjunction, to pin the goal walker.
:- dynamic test_neg_nested/0.
test_neg_nested :- ( true, \+ test_neg_fact(a) ).

%% Nested compound body arg — exercises recursive put_structure
:- dynamic test_nested_check/1.
test_nested_check(box(inner(_, _))).
:- dynamic test_nested_wrap/1.
test_nested_wrap(X) :- test_nested_check(box(inner(X, done))).

%% Variable first seen inside a nested structure, then reused where the
%% args-first emitter writes the outer set_* before the nested one.
%% test_share_mk/1 is p(f(W), W); deep is two levels; sib is two sibling
%% nests; twice reuses W twice at the outer level; the hd* facts are the
%% same shapes in a head (get_*/unify_*).
:- dynamic test_share_id/2, test_share_mk/1, test_share_deep/1,
           test_share_sib/1, test_share_twice/1, test_share_hd/1,
           test_share_hd_deep/1, test_share_multi/2.
test_share_id(X, X).
test_share_mk(Z) :- test_share_id(p(f(W), W), Z).
test_share_deep(Z) :- test_share_id(p(f(g(W)), W), Z).
test_share_sib(Z) :- test_share_id(p(f(W), g(W)), Z).
test_share_twice(Z) :- test_share_id(p(f(W), W, W), Z).
test_share_hd(p(f(W), W)).
test_share_hd_deep(p(f(g(W)), W)).
test_share_multi(A, B) :- test_share_id(p(A, B), A).
test_share_multi(Z, _) :- test_share_id(p(f(W), W), Z).

%% Path-local repair. test_branch_mk/1 is the reviewer's shape (the nested
%% structure is in the then arm). test_branch_or/1 puts that structure in
%% the right arm, so the left arm's set_variable is emitted first and must
%% not count as the right arm's write. test_branch_both/2 has the nested
%% pattern in both arms. test_branch_join/3 reads the variable again after
%% the join; both arms write it.
:- dynamic test_branch_id/2, test_branch_pick/1, test_branch_mk/1,
           test_branch_or/1, test_branch_both/2, test_branch_join/3.
test_branch_id(X, X).
test_branch_pick(then).
test_branch_pick(else).
test_branch_mk(Z) :-
    test_branch_pick(Arm),
    ( Arm = then
    -> test_branch_id(p(f(W), W), Z)
    ;  test_branch_id(q(W), Z)
    ).
test_branch_or(Z) :-
    ( test_branch_id(q(W), Z)
    ; test_branch_id(p(f(W), W), Z)
    ).
test_branch_both(Flag, Z) :-
    ( Flag = yes
    -> test_branch_id(p(f(W), W), Z)
    ;  test_branch_id(p(g(W), W), Z)
    ).
test_branch_join(Flag, Z, A) :-
    ( Flag = yes
    -> test_branch_id(p(f(W), W), Z)
    ;  test_branch_id(q(W), Z)
    ),
    test_branch_id(A, W).

:- dynamic test_failed/0.

:- dynamic test_sole_negation/0.
test_sole_negation :- \+ fail.

pass(Test) :-
    format('[PASS] ~w~n', [Test]).

fail_test(Test, Reason) :-
    format('[FAIL] ~w: ~w~n', [Test, Reason]),
    (   test_failed -> true ; assert(test_failed) ).

%% Tests
test_wam_facts :-
    Test = 'WAM: compile_facts',
    (   wam_target:compile_facts_to_wam(user:test_parent, 2, Code),
        atom_string(Code, S),
        sub_string(S, _, _, _, 'test_parent/2:'),
        sub_string(S, _, _, _, 'get_constant alice, A1'),
        sub_string(S, _, _, _, 'try_me_else'),
        sub_string(S, _, _, _, 'trust_me')
    ->  pass(Test)
    ;   fail_test(Test, 'Incorrect WAM output for facts')
    ).

test_wam_single_clause :-
    Test = 'WAM: single clause rule',
    (   wam_target:compile_predicate_to_wam(user:test_grandparent/2, [], Code),
        atom_string(Code, S),
        sub_string(S, _, _, _, 'test_grandparent/2:'),
        sub_string(S, _, _, _, 'allocate'),
        sub_string(S, _, _, _, 'get_variable'),
        sub_string(S, _, _, _, 'put_value'),
        sub_string(S, _, _, _, 'call test_parent/2'),
        sub_string(S, _, _, _, 'deallocate'),
        sub_string(S, _, _, _, 'execute test_parent/2')
    ->  pass(Test)
    ;   wam_target:compile_predicate_to_wam(user:test_grandparent/2, [], Code2),
        format(user_error, 'DEBUG: single clause output:~n~w~n', [Code2]),
        fail_test(Test, 'Incorrect WAM output for single clause')
    ).

test_wam_recursion :-
    Test = 'WAM: recursive rule (ancestor)',
    (   wam_target:compile_predicate_to_wam(user:test_ancestor/2, [], Code),
        atom_string(Code, S),
        sub_string(S, _, _, _, 'test_ancestor/2:'),
        sub_string(S, _, _, _, 'try_me_else'),
        sub_string(S, _, _, _, 'trust_me'),
        sub_string(S, _, _, _, 'execute test_parent/2'),
        sub_string(S, _, _, _, 'allocate'),
        sub_string(S, _, _, _, 'put_value'),
        sub_string(S, _, _, _, 'call test_parent/2'),
        sub_string(S, _, _, _, 'deallocate'),
        sub_string(S, _, _, _, 'execute test_ancestor/2')
    ->  pass(Test)
    ;   wam_target:compile_predicate_to_wam(user:test_ancestor/2, [], Code2),
        format(user_error, 'DEBUG: recursion output:~n~w~n', [Code2]),
        fail_test(Test, 'Incorrect WAM output for recursion')
    ).

test_wam_module :-
    Test = 'WAM: compile_wam_module (template)',
    (   wam_target:compile_wam_module([user:test_parent/2, user:test_grandparent/2], [module_name('FamilyModule')], Code),
        atom_string(Code, S),
        sub_string(S, _, _, _, 'WAM Module: FamilyModule'),
        sub_string(S, _, _, _, 'test_parent/2:'),
        sub_string(S, _, _, _, 'test_grandparent/2:')
    ->  pass(Test)
    ;   wam_target:compile_wam_module([user:test_parent/2, user:test_grandparent/2], [module_name('FamilyModule')], Code2),
        format(user_error, 'DEBUG: Failed Code:~n~w~n', [Code2]),
        fail_test(Test, 'Incorrect WAM module output from template')
    ).

test_wam_put_structure :-
    Test = 'WAM: put_structure for compound body args',
    (   wam_target:compile_predicate_to_wam(user:test_wrap/1, [], Code),
        atom_string(Code, S),
        sub_string(S, _, _, _, 'put_structure pair/2')
    ->  pass(Test)
    ;   (   wam_target:compile_predicate_to_wam(user:test_wrap/1, [], Code2)
        ->  format(user_error, 'DEBUG: put_structure output:~n~w~n', [Code2])
        ;   format(user_error, 'DEBUG: compile_predicate_to_wam failed~n', [])
        ),
        fail_test(Test, 'Missing put_structure in compound body arg output')
    ).

test_wam_compound_head :-
    Test = 'WAM: compound head (get_structure)',
    (   wam_target:compile_predicate_to_wam(user:test_color/2, [], Code),
        atom_string(Code, S),
        sub_string(S, _, _, _, 'get_structure rgb/3'),
        sub_string(S, _, _, _, 'unify_constant 255'),
        sub_string(S, _, _, _, 'get_constant red')
    ->  pass(Test)
    ;   (   wam_target:compile_predicate_to_wam(user:test_color/2, [], Code2)
        ->  format(user_error, 'DEBUG: compound head output:~n~w~n', [Code2])
        ;   format(user_error, 'DEBUG: compile failed~n', [])
        ),
        fail_test(Test, 'Missing get_structure in compound head output')
    ).

test_wam_nested_put_structure :-
    Test = 'WAM: nested put_structure for compound body args',
    (   wam_target:compile_predicate_to_wam(user:test_nested_wrap/1, [], Code),
        atom_string(Code, S),
        sub_string(S, _, _, _, 'put_structure box/1'),
        sub_string(S, _, _, _, 'put_structure inner/2')
    ->  pass(Test)
    ;   (   wam_target:compile_predicate_to_wam(user:test_nested_wrap/1, [], Code2)
        ->  format(user_error, 'DEBUG: nested put_structure output:~n~w~n', [Code2])
        ;   format(user_error, 'DEBUG: compile failed~n', [])
        ),
        fail_test(Test, 'Missing nested put_structure in output')
    ).

%% Multi-clause findall regression: every clause must have an
%  allocate/deallocate pair so the inner findall's post-end_aggregate
%  continuation can retrieve the caller cp from the env frame.
test_wam_multi_clause_findall_emits_allocate :-
    Test = 'WAM: multi-clause body with findall emits allocate/deallocate per clause',
    (   wam_target:compile_predicate_to_wam(user:test_multi_findall/1, [], Code),
        atom_string(Code, S),
        % Each of the three clause bodies should contain begin_aggregate
        % surrounded by allocate ... deallocate. Three pairs total.
        aggsubs_count(S, 'allocate', AllocCount),
        aggsubs_count(S, 'deallocate', DeallocCount),
        aggsubs_count(S, 'begin_aggregate', AggCount),
        AllocCount >= 3,
        DeallocCount >= 3,
        AggCount =:= 3
    ->  pass(Test)
    ;   wam_target:compile_predicate_to_wam(user:test_multi_findall/1, [], Code2),
        format(user_error, 'DEBUG: multi-clause findall output:~n~w~n', [Code2]),
        fail_test(Test, 'Multi-clause findall body missing allocate/deallocate per clause')
    ).

test_wam_aggregate_bound_template_not_reinitialised :-
    Test = 'WAM: aggregate template variables bound outside the aggregate are not reinitialised',
    (   wam_target:compile_predicate_to_wam(user:test_agg_bound_var/1, [], C1),
        wam_target:compile_predicate_to_wam(user:test_agg_head_arg/2, [], C2),
        wam_target:compile_predicate_to_wam(user:test_agg_fresh/1, [], C3),
        % X = a binds X's register (put_variable Rx, A1 for the =/2 call);
        % the aggregate collects that register without a second
        % put_variable Rx, Rx.
        agg_lines_before_begin(C1, Pre1),
        \+ ( member(L1, Pre1), self_put_variable(L1, _) ),
        % The head argument A is read through get_variable; only X, the
        % template variable first seen in the aggregate, is initialised.
        agg_lines_before_begin(C2, Pre2),
        findall(R, ( member(L2, Pre2), self_put_variable(L2, R) ), Inits2),
        length(Inits2, 1),
        once(( member(L2b, Pre2), split_string(L2b, " ,", " ", ["get_variable", HReg, "", "A1"]) )),
        \+ memberchk(HReg, Inits2),
        % Both template variables first seen in the aggregate: both
        % initialised (unchanged).
        agg_lines_before_begin(C3, Pre3),
        findall(R3, ( member(L3, Pre3), self_put_variable(L3, R3) ), Inits3),
        length(Inits3, 2)
    ->  pass(Test)
    ;   fail_test(Test, 'template variable bound outside the aggregate reinitialised')
    ).

%% agg_lines_before_begin(+Code, -Lines)
%  The trimmed instruction lines before the first begin_aggregate.
agg_lines_before_begin(Code, Lines) :-
    split_string(Code, "\n", " \t", All),
    append(Lines, [B|_], All),
    sub_string(B, 0, _, _, "begin_aggregate"),
    !.

%% self_put_variable(+Line, -Reg)
%  Line is `put_variable R, R` (the self-initialising form).
self_put_variable(Line, R) :-
    split_string(Line, " ,", " ", ["put_variable", R, "", R]).

test_wam_sole_negation_frame_gate :-
    Test = 'WAM: sole negation allocates for both inline rewrites, not for the runtime builtin',
    (   wam_target:compile_predicate_to_wam(
            user:test_sole_negation/0,
            [ite_use_y_level(true)],
            InlineCode),
        atom_string(InlineCode, Inline),
        sub_string(Inline, _, _, _, 'allocate'),
        sub_string(Inline, _, _, _, 'get_level Y1'),
        sub_string(Inline, _, _, _, 'cut Y1'),
        sub_string(Inline, _, _, _, 'deallocate'),
        wam_target:compile_predicate_to_wam_items(
            user:test_sole_negation/0,
            [ite_use_y_level(true)],
            InlineItems),
        member(allocate, InlineItems),
        member(get_level("Y1"), InlineItems),
        member(cut("Y1"), InlineItems),
        member(deallocate, InlineItems),
        wam_target:compile_predicate_to_wam(
            user:test_sole_negation/0,
            [ite_use_y_level(false)],
            LegacyCode),
        atom_string(LegacyCode, Legacy),
        % Legacy hard-cut rewrite ((G,!,fail);true): its `builtin_call !/0`
        % cuts to the env frame barrier, so the clause MUST get a frame
        % (goals_contain_hard_cut_negation/1) -- but no Y-level barrier.
        sub_string(Legacy, _, _, _, 'builtin_call !/0'),
        sub_string(Legacy, _, _, _, 'allocate'),
        \+ sub_string(Legacy, _, _, _, 'get_level'),
        sub_string(Legacy, _, _, _, 'deallocate'),
        wam_target:compile_predicate_to_wam(
            user:test_sole_negation/0,
            [ite_use_y_level(true), inline_not_as_failure(false)],
            RuntimeCode),
        atom_string(RuntimeCode, Runtime),
        sub_string(Runtime, _, _, _, 'builtin_call \\+/1, 1'),
        \+ sub_string(Runtime, _, _, _, 'allocate'),
        \+ sub_string(Runtime, _, _, _, 'get_level'),
        \+ sub_string(Runtime, _, _, _, 'deallocate')
    ->  pass(Test)
    ;   fail_test(Test, 'Sole-negation allocation gate did not match the inline Y-level rewrite')
    ).

%% Count non-overlapping occurrences of Sub in S.
aggsubs_count(S, Sub, N) :-
    findall(_, sub_string(S, _, _, _, Sub), Occurrences),
    length(Occurrences, N).

%% A2 indexing: when A1 is variable in every clause, the compiler
%% falls back to A2-based indexing. Three flavours, mirroring A1:
%%   all constants  → switch_on_constant_a2
%%   all compounds  → switch_on_structure_a2 (no lists)
%%   mixed types    → switch_on_term_a2
:- dynamic test_a2_const/2, test_a2_struct/2, test_a2_term/2.
test_a2_const(_, alpha).
test_a2_const(_, beta).
test_a2_const(_, gamma).

test_a2_struct(_, foo(_)).
test_a2_struct(_, bar(_, _)).
test_a2_struct(_, baz(_, _, _)).

test_a2_term(_, t).
test_a2_term(_, t(_, _)).
test_a2_term(_, []).
test_a2_term(_, [_|_]).

test_wam_a2_indexing :-
    Test = 'WAM: A2-arg indexing emits constant/structure/term variants',
    (   wam_target:compile_predicate_to_wam(user:test_a2_const/2, [], C1),
        wam_target:compile_predicate_to_wam(user:test_a2_struct/2, [], C2),
        wam_target:compile_predicate_to_wam(user:test_a2_term/2, [], C3),
        atom_string(C1, S1), atom_string(C2, S2), atom_string(C3, S3),
        sub_string(S1, _, _, _, 'switch_on_constant_a2'),
        sub_string(S2, _, _, _, 'switch_on_structure_a2'),
        sub_string(S3, _, _, _, 'switch_on_term_a2'),
        % Term-form should not be a degenerate structure/constant emit.
        \+ sub_string(S3, _, _, _, 'switch_on_structure_a2'),
        \+ sub_string(S3, _, _, _, 'switch_on_constant_a2 ')
    ->  pass(Test)
    ;   fail_test(Test, 'A2 indexing did not emit the expected pseudo-instruction')
    ).

%% Mixed-mode A1 indexing: predicates with a variable A1 clause
%% should now get a switch_on_constant_fallthrough for their indexed
%% prefix, instead of no A1 indexing.
:- dynamic test_mma_trailing/2, test_mma_middle/2, test_mma_first/2,
           test_mma_none/2.
test_mma_trailing(a, 1).
test_mma_trailing(b, 2).
test_mma_trailing(c, 3).
test_mma_trailing(_, 0).

test_mma_middle(a, 1).
test_mma_middle(_, 99).
test_mma_middle(b, 2).

test_mma_first(_, 0).
test_mma_first(a, 1).
test_mma_first(b, 2).

test_mma_none(a, 1).
test_mma_none(b, 2).
test_mma_none(c, 3).

%% Mixed-mode A2 indexing — mirror of the A1 case. Predicates whose
%% A1 is variable in every clause should now get
%% switch_on_constant_a2_fallthrough for their indexed A2 prefix
%% instead of dropping A2 indexing entirely.
:- dynamic test_mma2_trailing/3, test_mma2_middle/3, test_mma2_first/3,
           test_mma2_none/3.
test_mma2_trailing(_, error, red).
test_mma2_trailing(_, warn,  yellow).
test_mma2_trailing(_, ok,    green).
test_mma2_trailing(_, _,     gray).

test_mma2_middle(_, a, 1).
test_mma2_middle(_, _, 99).
test_mma2_middle(_, b, 2).

test_mma2_first(_, _, 0).
test_mma2_first(_, a, 1).
test_mma2_first(_, b, 2).

test_mma2_none(_, a, 1).
test_mma2_none(_, b, 2).
test_mma2_none(_, c, 3).

test_wam_mixed_mode_a2_indexing :-
    Test = 'WAM: mixed-mode A2 indexing emits switch_on_constant_a2_fallthrough',
    (   wam_target:compile_predicate_to_wam(user:test_mma2_trailing/3, [], C1),
        wam_target:compile_predicate_to_wam(user:test_mma2_middle/3, [], C2),
        wam_target:compile_predicate_to_wam(user:test_mma2_first/3, [], C3),
        wam_target:compile_predicate_to_wam(user:test_mma2_none/3, [], C4),
        atom_string(C1, S1), atom_string(C2, S2),
        atom_string(C3, S3), atom_string(C4, S4),
        % Trailing var A2: indexed prefix = error,warn,ok.
        sub_string(S1, _, _, _, 'switch_on_constant_a2_fallthrough'),
        % Middle var A2: indexed prefix = just `a`.
        sub_string(S2, _, _, _, 'switch_on_constant_a2_fallthrough'),
        % Var A2 first: no A2 indexing.
        \+ sub_string(S3, _, _, _, 'switch_on_constant_a2_fallthrough'),
        % No var A2: plain switch_on_constant_a2 (NOT fallthrough).
        sub_string(S4, _, _, _, 'switch_on_constant_a2 '),
        \+ sub_string(S4, _, _, _, 'switch_on_constant_a2_fallthrough')
    ->  pass(Test)
    ;   fail_test(Test,
                  'Mixed-mode A2 indexing did not emit the expected pseudo-instruction')
    ).

test_wam_mixed_mode_a1_indexing :-
    Test = 'WAM: mixed-mode A1 indexing emits switch_on_constant_fallthrough',
    (   wam_target:compile_predicate_to_wam(user:test_mma_trailing/2, [], C1),
        wam_target:compile_predicate_to_wam(user:test_mma_middle/2, [], C2),
        wam_target:compile_predicate_to_wam(user:test_mma_first/2, [], C3),
        wam_target:compile_predicate_to_wam(user:test_mma_none/2, [], C4),
        atom_string(C1, S1), atom_string(C2, S2),
        atom_string(C3, S3), atom_string(C4, S4),
        % Trailing var: indexed prefix is a,b,c → fallthrough form.
        sub_string(S1, _, _, _, 'switch_on_constant_fallthrough'),
        % Middle var: indexed prefix is just `a` → fallthrough form.
        sub_string(S2, _, _, _, 'switch_on_constant_fallthrough'),
        % Var first: no A1 indexing (falls back to A2).
        \+ sub_string(S3, _, _, _, 'switch_on_constant_fallthrough'),
        % No var clause: plain switch_on_constant (NOT the fallthrough form).
        sub_string(S4, _, _, _, 'switch_on_constant '),
        \+ sub_string(S4, _, _, _, 'switch_on_constant_fallthrough')
    ->  pass(Test)
    ;   fail_test(Test,
                  'Mixed-mode A1 indexing did not emit the expected pseudo-instruction')
    ).

test_wam_items_native_single_fact :-
    Test = 'WAM: native items API for single fact',
    ExpectedItems = [
        label("test_color/2"),
        get_structure("rgb/3", "A1"),
        unify_constant("255"),
        unify_constant("0"),
        unify_constant("0"),
        get_constant("red", "A2"),
        proceed
    ],
    (   wam_target:compile_predicate_to_wam_text(user:test_color/2, [], TextCode),
        wam_text_to_items(TextCode, BridgeItems),
        wam_target:compile_predicate_to_wam_items(user:test_color/2, [], Items),
        Items == ExpectedItems,
        Items == BridgeItems
    ->  pass(Test)
    ;   fail_test(Test, 'Native fact items do not match canonical WAM text shape')
    ).

test_wam_items_native_simple_tail_call :-
    Test = 'WAM: native items API for simple tail call',
    ExpectedItems = [
        label("test_alias/2"),
        allocate,
        get_variable("X1", "A1"),
        get_variable("X2", "A2"),
        put_value("X1", "A1"),
        put_value("X2", "A2"),
        deallocate,
        execute("test_parent/2")
    ],
    (   wam_target:compile_predicate_to_wam_text(user:test_alias/2, [], TextCode),
        wam_text_to_items(TextCode, BridgeItems),
        wam_target:compile_predicate_to_wam_items(user:test_alias/2, [], Items),
        Items == ExpectedItems,
        Items == BridgeItems
    ->  pass(Test)
    ;   fail_test(Test, 'Native simple-tail-call items do not match canonical WAM text shape')
    ).

test_wam_items_native_multi_goal_rule :-
    Test = 'WAM: native items API for simple multi-goal rule',
    ExpectedItems = [
        label("test_grandparent/2"),
        allocate,
        get_variable("X3", "A1"),
        get_variable("Y2", "A2"),
        put_value("X3", "A1"),
        put_variable("Y1", "A2"),
        call("test_parent/2", "2"),
        put_value("Y1", "A1"),
        put_value("Y2", "A2"),
        deallocate,
        execute("test_parent/2")
    ],
    (   wam_target:compile_predicate_to_wam(user:test_grandparent/2, [], LegacyCode),
        wam_target:compile_predicate_to_wam_text(user:test_grandparent/2, [], TextCode),
        wam_target:compile_predicate_to_wam_items(user:test_grandparent/2, [], Items),
        LegacyCode == TextCode,
        Items == ExpectedItems,
        wam_text_to_items(TextCode, Items),
        member(label("test_grandparent/2"), Items),
        member(allocate, Items),
        member(call("test_parent/2", "2"), Items),
        member(execute("test_parent/2"), Items)
    ->  pass(Test)
    ;   fail_test(Test, 'Explicit text/items APIs do not match legacy WAM output')
    ).

test_wam_items_native_simple_builtin :-
    Test = 'WAM: native items API for simple builtin call',
    ExpectedItems = [
        label("test_len/2"),
        get_variable("X1", "A1"),
        get_variable("X2", "A2"),
        put_value("X1", "A1"),
        put_value("X2", "A2"),
        builtin_call("length/2", "2"),
        proceed
    ],
    (   wam_target:compile_predicate_to_wam_text(user:test_len/2, [], TextCode),
        wam_text_to_items(TextCode, BridgeItems),
        wam_target:compile_predicate_to_wam_items(user:test_len/2, [], Items),
        Items == ExpectedItems,
        Items == BridgeItems
    ->  pass(Test)
    ;   fail_test(Test, 'Native simple-builtin items do not match canonical WAM text shape')
    ).

test_wam_items_native_compound_body_arg :-
    Test = 'WAM: native items API for compound body arg',
    ExpectedItems = [
        label("test_wrap/1"),
        allocate,
        get_variable("X1", "A1"),
        put_structure("pair/2", "A1"),
        set_value("X1"),
        set_constant("done"),
        deallocate,
        execute("test_check/1")
    ],
    (   wam_target:compile_predicate_to_wam_text(user:test_wrap/1, [], TextCode),
        wam_text_to_items(TextCode, BridgeItems),
        wam_target:compile_predicate_to_wam_items(user:test_wrap/1, [], Items),
        Items == ExpectedItems,
        Items == BridgeItems,
        member(put_structure("pair/2", "A1"), Items)
    ->  pass(Test)
    ;   fail_test(Test, 'Native compound-body-arg items do not match canonical WAM text shape')
    ).

test_wam_items_native_nested_compound_body_arg :-
    Test = 'WAM: native items API for nested compound body arg',
    ExpectedItems = [
        label("test_nested_wrap/1"),
        allocate,
        get_variable("X1", "A1"),
        put_structure("box/1", "A1"),
        set_variable("X3"),
        put_structure("inner/2", "X3"),
        set_value("X1"),
        set_constant("done"),
        deallocate,
        execute("test_nested_check/1")
    ],
    (   wam_target:compile_predicate_to_wam_text(user:test_nested_wrap/1, [], TextCode),
        wam_text_to_items(TextCode, BridgeItems),
        wam_target:compile_predicate_to_wam_items(user:test_nested_wrap/1, [], Items),
        Items == ExpectedItems,
        Items == BridgeItems,
        member(put_structure("box/1", "A1"), Items),
        member(put_structure("inner/2", "X3"), Items)
    ->  pass(Test)
    ;   fail_test(Test, 'Native nested-compound-body-arg items do not match canonical WAM text shape')
    ).

test_wam_items_native_list_body_arg :-
    Test = 'WAM: native items API for list body arg',
    ExpectedItems = [
        label("test_list_wrap/1"),
        allocate,
        get_variable("X1", "A1"),
        put_list("A1"),
        set_value("X1"),
        set_variable("X3"),
        put_structure("[|]/2", "X3"),
        set_constant("done"),
        set_constant("[]"),
        deallocate,
        execute("test_list_check/1")
    ],
    (   wam_target:compile_predicate_to_wam_text(user:test_list_wrap/1, [], TextCode),
        wam_text_to_items(TextCode, BridgeItems),
        wam_target:compile_predicate_to_wam_items(user:test_list_wrap/1, [], Items),
        Items == ExpectedItems,
        Items == BridgeItems,
        member(put_list("A1"), Items),
        member(put_structure("[|]/2", "X3"), Items)
    ->  pass(Test)
    ;   fail_test(Test, 'Native list-body-arg items do not match canonical WAM text shape')
    ).

test_wam_items_compound_arg_legacy_order_fallback :-
    Test = 'WAM: items API compound arg legacy-order fallback',
    Options = [args_first_emission(false)],
    (   wam_target:compile_predicate_to_wam_text(user:test_nested_wrap/1, Options, TextCode),
        wam_text_to_items(TextCode, BridgeItems),
        wam_target:compile_predicate_to_wam_items(user:test_nested_wrap/1, Options, Items),
        Items == BridgeItems,
        member(put_structure("box/1", "A1"), Items),
        member(put_structure("inner/2", "X3"), Items)
    ->  pass(Test)
    ;   fail_test(Test, 'Compound body arg legacy-order fallback does not match canonical WAM text shape')
    ).

test_wam_items_native_linear_fact_clauses :-
    Test = 'WAM: native items API for linear multi-clause facts',
    ExpectedItems = [
        label("test_linear_fact/1"),
        try_me_else("L_test_linear_fact_1_2"),
        get_variable("X1", "A1"),
        proceed,
        label("L_test_linear_fact_1_2"),
        trust_me,
        label("L_test_linear_fact_1_2_body"),
        get_variable("X1", "A1"),
        proceed
    ],
    (   wam_target:compile_predicate_to_wam_text(user:test_linear_fact/1, [], TextCode),
        wam_text_to_items(TextCode, BridgeItems),
        wam_target:compile_predicate_to_wam_items(user:test_linear_fact/1, [], Items),
        Items == ExpectedItems,
        Items == BridgeItems,
        \+ member(switch_on_constant(_), Items),
        member(try_me_else("L_test_linear_fact_1_2"), Items),
        member(trust_me, Items)
    ->  pass(Test)
    ;   fail_test(Test, 'Native linear fact items do not match canonical WAM text shape')
    ).

test_wam_items_native_linear_rule_clauses :-
    Test = 'WAM: native items API for linear multi-clause rules',
    ExpectedItems = [
        label("test_linear_three/1"),
        try_me_else("L_test_linear_three_1_2"),
        allocate,
        get_variable("X1", "A1"),
        put_value("X1", "A1"),
        deallocate,
        execute("test_linear_a/1"),
        label("L_test_linear_three_1_2"),
        retry_me_else("L_test_linear_three_1_3"),
        label("L_test_linear_three_1_2_body"),
        allocate,
        get_variable("X1", "A1"),
        put_value("X1", "A1"),
        deallocate,
        execute("test_linear_b/1"),
        label("L_test_linear_three_1_3"),
        trust_me,
        label("L_test_linear_three_1_3_body"),
        allocate,
        deallocate,
        execute("test_linear_c/1")
    ],
    (   wam_target:compile_predicate_to_wam_text(user:test_linear_three/1, [], TextCode),
        wam_text_to_items(TextCode, BridgeItems),
        wam_target:compile_predicate_to_wam_items(user:test_linear_three/1, [], Items),
        Items == ExpectedItems,
        Items == BridgeItems,
        \+ member(switch_on_constant(_), Items),
        member(retry_me_else("L_test_linear_three_1_3"), Items),
        member(execute("test_linear_c/1"), Items)
    ->  pass(Test)
    ;   fail_test(Test, 'Native linear rule items do not match canonical WAM text shape')
    ).

test_wam_items_native_switch_on_constant_index :-
    Test = 'WAM: native items API for switch_on_constant indexed clauses',
    ExpectedItems = [
        label("test_parent/2"),
        switch_on_constant(["alice:default", "bob:L_test_parent_2_2_body"]),
        try_me_else("L_test_parent_2_2"),
        get_constant("alice", "A1"),
        get_constant("bob", "A2"),
        proceed,
        label("L_test_parent_2_2"),
        trust_me,
        label("L_test_parent_2_2_body"),
        get_constant("bob", "A1"),
        get_constant("charlie", "A2"),
        proceed
    ],
    (   wam_target:compile_predicate_to_wam_text(user:test_parent/2, [], TextCode),
        wam_text_to_items(TextCode, BridgeItems),
        wam_target:compile_predicate_to_wam_items(user:test_parent/2, [], Items),
        wam_target:wam_predicate_clauses(user:test_parent/2, [], Pred, Arity, Clauses),
        wam_target:compile_clauses_to_wam_items_native(Pred, Arity, Clauses, [], NativeItems),
        NativeItems == ExpectedItems,
        Items == ExpectedItems,
        Items == BridgeItems,
        member(switch_on_constant(["alice:default", "bob:L_test_parent_2_2_body"]), Items),
        member(label("test_parent/2"), Items)
    ->  pass(Test)
    ;   fail_test(Test, 'Native switch_on_constant items do not match canonical WAM text shape')
    ).

test_wam_items_native_switch_on_constant_fallthrough_index :-
    Test = 'WAM: native items API for switch_on_constant_fallthrough indexed clauses',
    ExpectedItems = [
        label("test_mma_middle/2"),
        switch_on_constant_fallthrough(["a:default"]),
        try_me_else("L_test_mma_middle_2_2"),
        get_constant("a", "A1"),
        get_constant("1", "A2"),
        proceed,
        label("L_test_mma_middle_2_2"),
        retry_me_else("L_test_mma_middle_2_3"),
        label("L_test_mma_middle_2_2_body"),
        get_variable("X1", "A1"),
        get_constant("99", "A2"),
        proceed,
        label("L_test_mma_middle_2_3"),
        trust_me,
        label("L_test_mma_middle_2_3_body"),
        get_constant("b", "A1"),
        get_constant("2", "A2"),
        proceed
    ],
    (   wam_target:compile_predicate_to_wam_text(user:test_mma_middle/2, [], TextCode),
        wam_text_to_items(TextCode, BridgeItems),
        wam_target:compile_predicate_to_wam_items(user:test_mma_middle/2, [], Items),
        wam_target:wam_predicate_clauses(user:test_mma_middle/2, [], Pred, Arity, Clauses),
        wam_target:compile_clauses_to_wam_items_native(Pred, Arity, Clauses, [], NativeItems),
        NativeItems == ExpectedItems,
        Items == ExpectedItems,
        Items == BridgeItems,
        member(switch_on_constant_fallthrough(["a:default"]), Items),
        member(label("test_mma_middle/2"), Items)
    ->  pass(Test)
    ;   fail_test(Test, 'Native switch_on_constant_fallthrough items do not match canonical WAM text shape')
    ).

test_wam_items_native_switch_on_constant_a2_index :-
    Test = 'WAM: native items API for switch_on_constant_a2 indexed clauses',
    ExpectedItems = [
        label("test_a2_const/2"),
        switch_on_constant_a2(["alpha:default", "beta:L_test_a2_const_2_2", "gamma:L_test_a2_const_2_3"]),
        try_me_else("L_test_a2_const_2_2"),
        get_variable("X1", "A1"),
        get_constant("alpha", "A2"),
        proceed,
        label("L_test_a2_const_2_2"),
        retry_me_else("L_test_a2_const_2_3"),
        label("L_test_a2_const_2_2_body"),
        get_variable("X1", "A1"),
        get_constant("beta", "A2"),
        proceed,
        label("L_test_a2_const_2_3"),
        trust_me,
        label("L_test_a2_const_2_3_body"),
        get_variable("X1", "A1"),
        get_constant("gamma", "A2"),
        proceed
    ],
    (   wam_target:compile_predicate_to_wam_text(user:test_a2_const/2, [], TextCode),
        wam_text_to_items(TextCode, BridgeItems),
        wam_target:compile_predicate_to_wam_items(user:test_a2_const/2, [], Items),
        wam_target:wam_predicate_clauses(user:test_a2_const/2, [], Pred, Arity, Clauses),
        wam_target:compile_clauses_to_wam_items_native(Pred, Arity, Clauses, [], NativeItems),
        NativeItems == ExpectedItems,
        Items == ExpectedItems,
        Items == BridgeItems,
        member(switch_on_constant_a2(_), Items),
        member(label("test_a2_const/2"), Items)
    ->  pass(Test)
    ;   fail_test(Test, 'Native switch_on_constant_a2 items do not match canonical WAM text shape')
    ).

test_wam_items_native_switch_on_constant_a2_fallthrough_index :-
    Test = 'WAM: native items API for switch_on_constant_a2_fallthrough indexed clauses',
    ExpectedItems = [
        label("test_mma2_trailing/3"),
        switch_on_constant_a2_fallthrough(["error:default", "warn:L_test_mma2_trailing_3_2", "ok:L_test_mma2_trailing_3_3"]),
        try_me_else("L_test_mma2_trailing_3_2"),
        get_variable("X1", "A1"),
        get_constant("error", "A2"),
        get_constant("red", "A3"),
        proceed,
        label("L_test_mma2_trailing_3_2"),
        retry_me_else("L_test_mma2_trailing_3_3"),
        label("L_test_mma2_trailing_3_2_body"),
        get_variable("X1", "A1"),
        get_constant("warn", "A2"),
        get_constant("yellow", "A3"),
        proceed,
        label("L_test_mma2_trailing_3_3"),
        retry_me_else("L_test_mma2_trailing_3_4"),
        label("L_test_mma2_trailing_3_3_body"),
        get_variable("X1", "A1"),
        get_constant("ok", "A2"),
        get_constant("green", "A3"),
        proceed,
        label("L_test_mma2_trailing_3_4"),
        trust_me,
        label("L_test_mma2_trailing_3_4_body"),
        get_variable("X1", "A1"),
        get_variable("X2", "A2"),
        get_constant("gray", "A3"),
        proceed
    ],
    (   wam_target:compile_predicate_to_wam_text(user:test_mma2_trailing/3, [], TextCode),
        wam_text_to_items(TextCode, BridgeItems),
        wam_target:compile_predicate_to_wam_items(user:test_mma2_trailing/3, [], Items),
        wam_target:wam_predicate_clauses(user:test_mma2_trailing/3, [], Pred, Arity, Clauses),
        wam_target:compile_clauses_to_wam_items_native(Pred, Arity, Clauses, [], NativeItems),
        NativeItems == ExpectedItems,
        Items == ExpectedItems,
        Items == BridgeItems,
        member(switch_on_constant_a2_fallthrough(_), Items),
        member(label("test_mma2_trailing/3"), Items)
    ->  pass(Test)
    ;   fail_test(Test, 'Native switch_on_constant_a2_fallthrough items do not match canonical WAM text shape')
    ).

test_wam_items_a2_structure_term_indexes_still_bridge :-
    Test = 'WAM: A2 structure/term indexed multi-clause items still use bridge',
    (   wam_target:wam_predicate_clauses(user:test_a2_struct/2, [], Pred1, Arity1, Clauses1),
        \+ wam_target:compile_clauses_to_wam_items_native(Pred1, Arity1, Clauses1, [], _NativeItems1),
        wam_target:compile_predicate_to_wam_text(user:test_a2_struct/2, [], TextCode1),
        wam_text_to_items(TextCode1, BridgeItems1),
        wam_target:compile_predicate_to_wam_items(user:test_a2_struct/2, [], Items1),
        Items1 == BridgeItems1,
        member(switch_on_structure_a2(_), Items1),
        wam_target:wam_predicate_clauses(user:test_a2_term/2, [], Pred2, Arity2, Clauses2),
        \+ wam_target:compile_clauses_to_wam_items_native(Pred2, Arity2, Clauses2, [], _NativeItems2),
        wam_target:compile_predicate_to_wam_text(user:test_a2_term/2, [], TextCode2),
        wam_text_to_items(TextCode2, BridgeItems2),
        wam_target:compile_predicate_to_wam_items(user:test_a2_term/2, [], Items2),
        Items2 == BridgeItems2,
        member(switch_on_term_a2(_), Items2)
    ->  pass(Test)
    ;   fail_test(Test, 'A2 structure/term indexed predicates did not remain on bridge')
    ).

test_wam_bare_negation_emits_allocate :-
    Test = 'WAM: clause whose only goal is \\+ still gets an env frame',
    (   wam_target:compile_predicate_to_wam(user:test_neg_bare/0, [], Code),
        atom_string(Code, S),
        % The hard-cut rewrite must be there...
        sub_string(S, _, _, _, 'builtin_call !/0'),
        % ...and so must the frame its cut barrier lives on.
        sub_string(S, _, _, _, 'allocate'),
        sub_string(S, _, _, _, 'deallocate')
    ->  pass(Test)
    ;   wam_target:compile_predicate_to_wam(user:test_neg_bare/0, [], Code2),
        format(user_error, 'DEBUG: bare negation output:~n~w~n', [Code2]),
        fail_test(Test, 'negation clause emitted without an environment frame')
    ).

%% The first emitted set_*/unify_* for a register is *_variable. A
%% *_value with no *_variable (the register was initialized by
%% get_variable/put_variable) is fine.
test_wam_shared_var_emission_order :-
    Test = 'WAM: first emitted set/unify for a register is *_variable',
    Shapes = [
        user:test_share_mk/1-set,
        user:test_share_deep/1-set,
        user:test_share_sib/1-set,
        user:test_share_twice/1-set,
        user:test_share_hd/1-unify,
        user:test_share_hd_deep/1-unify
    ],
    (   forall(member(PI-Fam, Shapes), share_shape_items_ok(PI, Fam, [])),
        share_shape_items_ok(user:test_share_mk/1, set, [args_first_emission(false)]),
        wam_target:compile_predicate_to_wam_items(user:test_share_multi/2, [], Multi),
        \+ reg_value_precedes_variable(Multi),
        multi_preserves_initialized_set_value(Multi)
    ->  pass(Test)
    ;   fail_test(Test, 'a *_value precedes *_variable for the same register')
    ).

share_shape_items_ok(PI, Fam, Options) :-
    (   wam_target:compile_predicate_to_wam_items(PI, Options, Items),
        wam_target:compile_predicate_to_wam_text(PI, Options, Text),
        wam_text_to_items(Text, TextItems),
        Items == TextItems,
        \+ reg_value_precedes_variable(Items),
        has_ordered_var_value_pair(Items, Fam)
    ->  true
    ;   format(user_error, 'DEBUG shared-var order ~w ~w~n', [PI, Options]),
        (   wam_target:compile_predicate_to_wam(PI, Options, Code)
        ->  format(user_error, '~w~n', [Code])
        ;   true
        ),
        fail
    ).

reg_value_precedes_variable(Items) :-
    setof(Fam-Reg,
          I^Kind^Item^( nth0(I, Items, Item),
                        set_unify_occ(Item, Fam, Kind, Reg) ),
          Keys),
    member(Fam-Reg, Keys),
    findall(I-Kind,
            ( nth0(I, Items, Item),
              set_unify_occ(Item, Fam, Kind, Reg) ),
            Occs),
    Occs = [_-value|_],
    member(_-variable, Occs),
    !.

has_ordered_var_value_pair(Items, Fam) :-
    nth0(I, Items, Item),
    set_unify_occ(Item, Fam, variable, Reg),
    nth0(J, Items, Later),
    J > I,
    set_unify_occ(Later, Fam, value, Reg),
    !.

set_unify_occ(set_variable(Reg), set, variable, Reg).
set_unify_occ(set_value(Reg), set, value, Reg).
set_unify_occ(unify_variable(Reg), unify, variable, Reg).
set_unify_occ(unify_value(Reg), unify, value, Reg).

%% Clause 1 initializes A1 with get_variable and copies it with
%% set_value. That set_value must not be rewritten just because a later
%% clause set_variables the same register number.
multi_preserves_initialized_set_value(Items) :-
    member(get_variable(Reg, A1), Items),
    arg1_register(A1),
    member(set_value(Reg), Items),
    \+ member(set_variable(Reg), Items).

arg1_register("A1") :- !.
arg1_register('A1').

%% An intervening store into the same register blocks the opcode swap.
%% A put_structure of a different register does not: that is the mk/1
%% shape. set_value reads, so two early set_values still swap.
test_wam_swap_skips_intervening_write :-
    Test = 'WAM: var/value swap skips a register rewritten between the pair',
    SwapText = "    set_value X4\n    put_structure f/1, X3\n    set_variable X4\n",
    BlockText = "    set_value X4\n    put_structure g/1, X4\n    set_variable X4\n",
    TwiceText = "    set_value X4\n    set_value X4\n    put_structure f/1, X3\n    set_variable X4\n",
    BlockGet = "    set_value X1\n    get_variable X1, A1\n    set_variable X1\n",
    (   wam_target:fix_emitted_var_value_order(SwapText, SwapOut),
        split_string(SwapOut, "\n", "", [Swap1|_]),
        sub_string(Swap1, _, _, _, "set_variable X4"),
        wam_target:fix_emitted_var_value_order(BlockText, BlockText),
        wam_target:fix_emitted_var_value_order(BlockGet, BlockGet),
        wam_target:fix_emitted_var_value_order(TwiceText, TwiceOut),
        split_string(TwiceOut, "\n", "", [Twice1, Twice2|_]),
        sub_string(Twice1, _, _, _, "set_variable X4"),
        sub_string(Twice2, _, _, _, "set_value X4"),
        wam_target:fix_emitted_var_value_items(
            [set_value("X4"), put_structure("g/1", "X4"), set_variable("X4")],
            [set_value("X4"), put_structure("g/1", "X4"), set_variable("X4")]),
        wam_target:fix_emitted_var_value_items(
            [set_value("X4"), put_structure("f/1", "X3"), set_variable("X4")],
            [set_variable("X4"), put_structure("f/1", "X3"), set_value("X4")])
    ->  pass(Test)
    ;   fail_test(Test, 'intervening register write did not control the swap')
    ).

%% A set_variable in one arm of a disjunction or if-then-else must not
%% satisfy the other arm. At the join, a register is initialized only
%% when every incoming arm wrote it, and a post-join *_value is not
%% paired with an in-arm *_variable. An intervening store still blocks
%% a swap inside the arm that has the pair.
test_wam_branch_var_value_is_path_local :-
    Test = 'WAM: var/value repair is per alternative, not per clause',
    Opts = [ite_use_y_level(true), inline_bagof_setof(true)],
    Mask = [
        try_me_else("Le"),
        set_variable("Y1"),
        jump("Lc"),
        label("Le"),
        trust_me,
        set_value("Y1"),
        put_structure("f/1", "X4"),
        set_variable("Y1"),
        label("Lc")
    ],
    MaskFixed = [
        try_me_else("Le"),
        set_variable("Y1"),
        jump("Lc"),
        label("Le"),
        trust_me,
        set_variable("Y1"),
        put_structure("f/1", "X4"),
        set_value("Y1"),
        label("Lc")
    ],
    Blocked = [
        try_me_else("Le"),
        set_variable("Y1"),
        jump("Lc"),
        label("Le"),
        trust_me,
        set_value("X4"),
        put_structure("g/1", "X4"),
        set_variable("X4"),
        label("Lc")
    ],
    OneArm = [
        try_me_else("Le"),
        set_variable("Y1"),
        jump("Lc"),
        label("Le"),
        trust_me,
        put_constant("a", "A1"),
        label("Lc"),
        set_value("Y1")
    ],
    (   wam_target:fix_emitted_var_value_items(Mask, MaskFixed),
        wam_target:fix_emitted_var_value_items(Blocked, Blocked),
        wam_target:fix_emitted_var_value_items(OneArm, OneArm),
        branch_text_arms_ordered(user:test_branch_mk/1, Opts),
        branch_text_arms_ordered(user:test_branch_or/1, Opts),
        branch_text_arms_ordered(user:test_branch_both/2, Opts),
        branch_text_arms_ordered(user:test_branch_join/3, Opts)
    ->  pass(Test)
    ;   fail_test(Test, 'one alternative initialized a register for another')
    ).

%% The two branches' variable maps must stay apart: unifying them (once done
%% to compare them) bound a variable of one branch to a constant or a variable
%% of the other in the code compiled after the construct. Here A is a new
%% variable in the last arm, so no call there may get a constant for it.
:- dynamic test_maps_k/2, test_maps_or/1, test_maps_ite/1.
test_maps_k(_, _).
test_maps_or(b) :- ( ( test_maps_k(A, [[]]) ; test_maps_k(A, [A]) ) ; test_maps_k(A, _) ).
test_maps_ite(X) :- ( ( X = b -> test_maps_k(A, [[]]) ; test_maps_k(A, [A]) ) ; test_maps_k(A, _) ).

test_wam_branch_maps_not_unified :-
    Test = 'WAM: the variable maps of two branches are not unified',
    (   forall(( member(P, [test_maps_or/1, test_maps_ite/1]),
                 member(Opts, [[], [ite_use_y_level(true)]]) ),
               (   compile_predicate_to_wam_items(user:P, Opts, Items),
                   findall(A1, ( nth1(K, Items, call("test_maps_k/2", _)), K0 is K - 1,
                                 findall(I, ( between(1, K0, J), nth1(J, Items, I), a1_load(I) ), Loads),
                                 last(Loads, A1) ), A1s),
                   A1s = [_, _, _],
                   \+ memberchk(put_constant(_, "A1"), A1s)
               ))
    ->  pass(Test)
    ;   fail_test(Test, 'a branch variable was compiled as a constant of another branch')
    ).

a1_load(I) :- I =.. [Op|Args], sub_atom(Op, 0, _, _, put_), last(Args, "A1").

branch_text_arms_ordered(PI, Opts) :-
    wam_target:compile_predicate_to_wam(PI, Opts, Text),
    \+ arm_has_value_before_variable(Text).

arm_has_value_before_variable(Text) :-
    split_string(Text, "\n", "", Lines),
    ctrl_chunks(Lines, [], Chunks),
    member(Chunk, Chunks),
    chunk_value_before_variable(Chunk).

ctrl_chunks([], Acc, [Acc]).
ctrl_chunks([Line|Rest], Acc, Chunks) :-
    (   ctrl_boundary(Line)
    ->  Chunks = [Acc|More],
        ctrl_chunks(Rest, [Line], More)
    ;   append(Acc, [Line], Acc1),
        ctrl_chunks(Rest, Acc1, Chunks)
    ).

ctrl_boundary(Line) :-
    split_string(Line, " \t", " \t", [Op|_]),
    (   member(Op, ["try_me_else", "retry_me_else", "trust_me", "jump", "fail"])
    ;   string_concat(_, ":", Op)
    ).

chunk_value_before_variable(Chunk) :-
    setof(Fam-Reg,
          I^Kind^Line^( nth0(I, Chunk, Line),
                        line_kind(Line, Fam, Kind, Reg) ),
          Keys),
    member(Fam-Reg, Keys),
    findall(Kind,
            ( member(Line, Chunk),
              line_kind(Line, Fam, Kind, Reg) ),
            Occs),
    Occs = [value|_],
    member(variable, Occs),
    !.

line_kind(Line, Fam, Kind, Reg) :-
    split_string(Line, " \t", " \t", [Op, Reg]),
    (   Op = "set_variable", Fam = set, Kind = variable
    ;   Op = "set_value", Fam = set, Kind = value
    ;   Op = "unify_variable", Fam = unify, Kind = variable
    ;   Op = "unify_value", Fam = unify, Kind = value
    ).

%% next_x_reg/3 only increments, and a fresh varmap starts each clause,
%% so one clause never allocates the same X register twice. The swap
%% pass relies on that.
test_wam_xreg_not_reused_within_clause :-
    Test = 'WAM: an X register is allocated at most once per clause',
    Preds = [
        user:test_share_mk/1, user:test_share_deep/1, user:test_share_sib/1,
        user:test_share_twice/1, user:test_share_hd/1, user:test_share_hd_deep/1,
        user:test_share_multi/2, user:test_ancestor/2, user:test_grandparent/2,
        user:test_wrap/1, user:test_list_wrap/1, user:test_color/2,
        user:test_multi_findall/1,
        user:test_branch_mk/1, user:test_branch_or/1,
        user:test_branch_both/2, user:test_branch_join/3
    ],
    (   forall(member(PI, Preds), xregs_allocated_once_per_clause(PI))
    ->  pass(Test)
    ;   fail_test(Test, 'an X register was allocated twice inside one clause')
    ).

xregs_allocated_once_per_clause(PI) :-
    wam_target:compile_predicate_to_wam_text(PI, [], Text),
    split_string(Text, "\n", "", Lines),
    clause_chunks(Lines, [], Chunks),
    forall(member(Chunk, Chunks), chunk_xregs_unique(Chunk)).

clause_chunks([], Acc, [Acc]).
clause_chunks([Line|Rest], Acc, Chunks) :-
    (   clause_boundary(Line)
    ->  Chunks = [Acc|More],
        clause_chunks(Rest, [], More)
    ;   append(Acc, [Line], Acc1),
        clause_chunks(Rest, Acc1, Chunks)
    ).

clause_boundary(Line) :-
    split_string(Line, " \t", " \t", [Op|_]),
    member(Op, ["try_me_else", "retry_me_else", "trust_me"]).

chunk_xregs_unique(Chunk) :-
    findall(Reg, (member(Line, Chunk), allocating_xreg(Line, Reg)), Regs),
    sort(Regs, Unique),
    length(Regs, N),
    length(Unique, N).

allocating_xreg(Line, Reg) :-
    split_string(Line, " \t,", " \t,", Parts),
    (   Parts = ["get_variable", Reg, _]
    ;   Parts = ["put_variable", Reg, _]
    ;   Parts = ["set_variable", Reg]
    ;   Parts = ["unify_variable", Reg]
    ),
    string_codes(Reg, [0'X|Digits]),
    Digits \== [],
    number_codes(_, Digits).

test_wam_nested_negation_emits_allocate :-
    Test = 'WAM: \\+ nested in a conjunction still gets an env frame',
    (   wam_target:compile_predicate_to_wam(user:test_neg_nested/0, [], Code),
        atom_string(Code, S),
        sub_string(S, _, _, _, 'builtin_call !/0'),
        sub_string(S, _, _, _, 'allocate'),
        sub_string(S, _, _, _, 'deallocate')
    ->  pass(Test)
    ;   fail_test(Test, 'nested negation clause emitted without an environment frame')
    ).

%% ---------------------------------------------------------------------
%% Branch variables and nested cuts. The answers are checked on the
%% backends (w3_* conformance programs, test_rattle_wam_random.pl); here
%% the emitted code is, in both cut modes.
%% ---------------------------------------------------------------------
:- dynamic user:bv_else/2, user:bv_then/2, user:bv_right/1, user:bv_left/1, user:bv_fail_then/2,
           user:bv_neg/2, user:bv_neg_arm/1, user:bv_forall/1, user:bv_cond_then/2, user:bv_nested/2,
           user:bv_deep/2, user:bv_call/2, user:bv_alias/2, user:bv_retry/2, user:bv_once/1,
           user:bv_once_first/1, user:bv_findall/2, user:bv_bare/2, user:bv_qualified/2,
           user:bv_both/2, user:bv_both_nested/2, user:bv_else_fails/2, user:bv_local/2,
           user:bv_agg/2, user:bv_two/3, user:bv_p/1, user:bv_k/2,
           user:bv_noop/2, user:bv_test/2, user:bv_call_g/2, user:bv_catch/2, user:bv_arg/2, user:bv_arg_then/2,
           user:bv_univ/3, user:bv_functor/3, user:bv_agg_arm/2, user:bv_agg_result/2, user:bv_inner_agg/2.
user:bv_p(1).
user:bv_p(2).
user:bv_k(X, X).
user:bv_else(X, Y) :- ( X > 1 -> true ; Z = 1 ), Y = f(Z).
user:bv_then(X, Y) :- ( X > 1 -> Z = X ; true ), Y = f(Z, Z).
user:bv_right(Y) :- ( fail ; Z = 1 ), Y = f(Z).
user:bv_left(Y) :- ( Z = 1 ; true ), Y = f(Z).
user:bv_fail_then(X, Y) :- ( X > 1 -> fail ; Z = 1 ), Y = f(Z).
user:bv_neg(X, Y) :- \+ ( bv_p(Z), Z > X ), Y = f(Z).
user:bv_neg_arm(Y) :- ( \+ ( bv_p(Z), Z > 5 ), bv_k(Z, Y) ; Y = none ).
user:bv_forall(Y) :- forall(bv_p(Z), Z > 0), bv_k(Z, 3), Y = Z.
user:bv_cond_then(X, Y) :- ( ( X = 1 ; bv_p(Z) ) -> bv_k(Z, Y) ; Y = none ).
user:bv_nested(X, R) :-
    ( X > 1, ( X > 2 -> A = big ; B = mid ), R0 = [A, B] ; R0 = [B] ), R = r(B, R0).
user:bv_deep(X, Y) :- ( X > 1 -> ( X > 2 -> ( X > 3 -> Z = 4 ; true ) ; Z = 2 ) ; true ), bv_k(Z, Y).
user:bv_call(X, Y) :- ( X > 1 -> true ; Z = 1 ), bv_k(Z, W), bv_k(W, V), Y = f(Z, V).
user:bv_alias(X, Y) :- ( X > 1 -> A = Z ; true ), Z = 1, Y = f(Z, A).
user:bv_retry(X, Y) :- ( bv_p(Z), bv_k(Z, X) ; bv_p(Y) ), bv_p(Z).
user:bv_once(Y) :- once(( bv_p(X), ( X > 5 -> true ; Z = X ), bv_k(Z, Y) )).
user:bv_once_first(ok) :- once(( bv_p(X), bv_k(X, Z), Z =:= 1 )).
user:bv_findall(X, L) :- findall(Z-Y, ( ( X > 1 -> true ; Z = 1 ), bv_k(Z, Y) ), L).
user:bv_bare(X, Y) :- ( X > 1 -> ( X > 2 ; Z = 1 ) ), Y = f(Z).
user:bv_agg(Y, L) :- findall(X, ( bv_p(X), bv_k(X, Z) ), L), bv_k(Z, Y).
user:bv_two(X, Y, R) :- ( X > 1 -> true ; Z = 1 ), ( Y > 1 -> W = Z ; true ), R = f(Z, W).
user:bv_both(X, Y) :- ( X > 1 -> Z = a ; Z = b ), Y = f(Z).
user:bv_both_nested(X, Y) :- ( X > 1 -> ( X > 2 -> Z = a ; Z = b ) ; Z = c ), Y = f(Z).
user:bv_else_fails(X, Y) :- ( X > 1 -> Z = a ; fail ), Y = f(Z).
user:bv_local(X, Y) :- ( X > 1 -> bv_p(Z), Z > 1 ; bv_k(W, 1), W > 0 ), Y = X.
% Goals that mention Z without binding it, or that are compiled specially.
user:bv_noop(X, Y) :- ( X > 1 -> bv_k(X, X), Z == Z ; Z = b ), bv_p(X), Y = Z.
user:bv_test(X, Y) :- ( X > 1 -> var(Z) ; Z = b ), bv_p(X), Y = Z.
user:bv_call_g(X, Y) :- ( X > 1 -> G = (Z = 1), call(G) ; Z = b ), bv_p(X), Y = Z.
user:bv_catch(X, Y) :- ( X > 1 -> catch(bv_k(Z, 1), _, true) ; Z = b ), bv_p(X), Y = Z.
user:bv_arg(X, Y) :- T = f(X, b), ( X > 1 -> arg(1, T, Z) ; Z = b ), bv_p(X), Y = Z.
user:bv_arg_then(X, Y) :- T = f(X, b), ( X > 1 -> arg(1, T, Z), bv_p(Z) ; Z = b ), bv_p(X), Y = Z.
user:bv_univ(N, X, Y) :- ( X > 1 -> Z =.. [N, X] ; Z = b ), bv_p(X), Y = Z.
user:bv_functor(N, X, Y) :- ( X > 1 -> functor(Z, N, 2) ; Z = b ), bv_p(X), Y = Z.
user:bv_agg_arm(X, Y) :- ( X > 1 -> findall(W, ( bv_p(W), bv_k(W, Z) ), _) ; Z = b ), bv_p(X), Y = Z.
user:bv_agg_result(X, Y) :- ( X > 1 -> findall(W, bv_p(W), Z) ; Z = b ), bv_p(X), Y = Z.
user:bv_inner_agg(X, L) :- findall(Z, ( ( X > 1 -> Z = a ; bv_p(Z) ), bv_p(X) ), L).
% As clause terms: SWI compiles Z = Z and other things away when it asserts.
bv_raw([(bv_raw(X, Y) :- ( X > 1 -> Z = Z ; Z = b ), bv_p(X), Y = Z),
        (bv_raw(X, Y) :- ( X > 1 -> Z = Z ; true ), bv_p(X), Y = Z),
        (bv_raw(X, Y) :- ( user:( X > 1 -> user:var(Z) ; Z = b ), bv_p(X), Y = Z )),
        (bv_raw(X, Y) :- ( X > 1 -> user:arg(1, X, Z) ; Z = b ), bv_p(X), Y = Z),
        (bv_raw(X, Y) :- ( X > 1 -> \+ bv_k(Z, 1) ; Z = b ), bv_p(X), Y = Z)]).

bv_modes([[], [ite_use_y_level(true)]]).

%  The code of a predicate or of a clause term, or a reason that there is
%  none: a compile that fails or raises must not look like a clean result.
bv_code(P, Opts, Result) :-
    (   catch(bv_compile(P, Opts, Items), E, true)
    ->  (   nonvar(E) -> Result = raised(E)
        ;   Items == [] -> Result = no_code
        ;   Result = items(Items)
        )
    ;   Result = compile_failed
    ).

bv_compile(N/A, Opts, Items) :- compile_predicate_to_wam_items(user:N/A, Opts, Items).
bv_compile((H :- B), Opts, Items) :-
    functor(H, N, A),
    compile_clauses_to_wam_items(N, A, [H-B], Opts, Items).

bv_shapes(Ps) :-
    bv_raw(Raw),
    append([bv_else/2, bv_then/2, bv_right/1, bv_left/1, bv_fail_then/2, bv_neg/2, bv_neg_arm/1,
            bv_forall/1, bv_cond_then/2, bv_nested/2, bv_deep/2, bv_call/2, bv_alias/2, bv_retry/2,
            bv_once/1, bv_once_first/1, bv_findall/2, bv_bare/2, bv_agg/2, bv_two/3, bv_both/2,
            bv_both_nested/2, bv_else_fails/2, bv_local/2, bv_noop/2, bv_test/2, bv_call_g/2,
            bv_catch/2, bv_arg/2, bv_arg_then/2, bv_univ/3, bv_functor/3, bv_agg_arm/2,
            bv_agg_result/2, bv_inner_agg/2], Raw, Ps).

test_wam_branch_vars_set_on_every_path :-
    Test = 'WAM: a branch variable has one cell on every path through a construct',
    bv_shapes(Ps),
    bv_modes(Modes),
    findall(P-Opts-Verdict,
            ( member(P, Ps), member(Opts, Modes), bv_verdict(P, Opts, Verdict) ),
            Verdicts),
    length(Ps, NP), length(Modes, NM), Expected is NP * NM, length(Verdicts, Got),
    findall(V, ( member(V, Verdicts), V \= _-_-ok(_) ), Bad),
    (   Got =:= Expected, Bad == []
    ->  pass(Test)
    ;   fail_test(Test, verdicts(Got, of(Expected))-Bad)
    ).

%  One verdict per shape and mode, always: ok(Paths) with the number of
%  complete paths walked (at least one), or what is wrong.
bv_verdict(P, Opts, Verdict) :-
    bv_code(P, Opts, Code),
    (   Code \= items(_)
    ->  Verdict = Code
    ;   Code = items(Items),
        (   append(_, [allocate|Body], Items)
        ->  findall(R, bv_walk(Body, Items, [], R), Rs),
            (   member(fault(F), Rs)
            ->  Verdict = fault(F)
            ;   include(==(end), Rs, Ends), length(Ends, N), N >= 1
            ->  Verdict = ok(N)
            ;   Verdict = no_complete_path
            )
        ;   Verdict = no_frame
        )
    ).

%  The checker itself: each way to have nothing to check is a verdict.
test_wam_branch_var_check_fails_closed :-
    Test = 'WAM: the branch-variable check reports code that is missing or wrong',
    Y = "Y1",
    (   bv_verdict(bv_no_such_predicate/2, [], V1), V1 \= ok(_),
        bv_verdict((bv_raw(_) :- '$wam_init'([_])), [], V2), V2 = raised(_),
        bv_verdict((bv_raw(_) :- ( bv_p(1) ; '$wam_init'([_]) )), [], V3), V3 = raised(_),
        bv_verdict(bv_p/1, [], no_frame),
        findall(R, bv_walk([put_value(Y, "A1"), proceed], [], [], R), [fault(read_unset(_))]),
        findall(R, bv_walk([put_variable(Y, "A1"), put_variable(Y, "A1"), proceed], [], [], R),
                [fault(new_again(_))]),
        findall(R, bv_walk([put_variable("X1", "A1"), call("p/1", _), put_value("X1", "A1"), proceed],
                           [], [], R), [fault(read_unset(_))]),
        findall(R, bv_walk([put_variable(Y, "A1"), put_value(Y, "A1"), proceed], [], [], R), [end]),
        findall(R, bv_walk([jump("L")], [], [], R), [fault(no_label(_))])
    ->  pass(Test)
    ;   fail_test(Test, 'the check passed something it should report')
    ).

%  bv_walk(+Code, +All, +Set, -Result): on backtracking, one result per path:
%  end, or fault(What). A fault is a Y or X register read before it is
%  written (a call ends every X), or written as a new variable a second time,
%  which loses its binding. A path that ends in fail/0 gives nothing.
bv_walk([], _, _, fault(runs_off_the_end)).
bv_walk([I|Is], All, Set, R) :-
    (   I = try_me_else(L)
    ->  (   bv_walk(Is, All, Set, R)
        ;   bv_jump(L, All, Set, R)
        )
    ;   I = jump(L)
    ->  bv_jump(L, All, Set, R)
    ;   ( I == proceed ; I = execute(_) )
    ->  R = end
    ;   I = builtin_call(F, _), text_to_string(F, "fail/0")
    ->  fail
    ;   I = call(_, _)
    ->  exclude([Reg]>>sub_string(Reg, 0, 1, _, "X"), Set, Set1),
        bv_walk(Is, All, Set1, R)
    ;   I =.. [Op|Args],
        findall(Reg, ( member(A, Args), bv_register(A, Reg) ), Regs),
        (   ( Regs == [] ; memberchk(Op, [get_level, cut, begin_aggregate]) )
        ->  bv_walk(Is, All, Set, R)
        ;   sub_atom(Op, _, _, 0, '_variable')
        ->  Regs = [Reg|_],
            (   memberchk(Reg, Set)
            ->  R = fault(new_again(I))
            ;   bv_walk(Is, All, [Reg|Set], R)
            )
        ;   Op == put_structure_dyn
        ->  last(Regs, Reg), bv_walk(Is, All, [Reg|Set], R)
        ;   member(Reg, Regs), \+ memberchk(Reg, Set)
        ->  R = fault(read_unset(I))
        ;   bv_walk(Is, All, Set, R)
        )
    ).

bv_register(A, Reg) :-
    ( string(A) ; atom(A) ),
    text_to_string(A, Reg),
    sub_string(Reg, 0, 1, _, K), memberchk(K, ["X", "Y"]),
    sub_string(Reg, 1, _, 0, D), catch(number_string(_, D), _, fail).

bv_jump(L, All, Set, R) :-
    (   bv_goto(L, All, Rest)
    ->  bv_walk(Rest, All, Set, R)
    ;   R = fault(no_label(L))
    ).

bv_goto(L, All, Rest) :-
    text_to_string(L, LS),
    append(_, [label(L1)|Rest], All),
    text_to_string(L1, LS), !.

bv_self_init(put_variable(A, B)) :- text_to_string(A, S), text_to_string(B, S).

test_wam_branch_var_init_place :-
    Test = 'WAM: a branch variable is initialised before the choice point, and only when needed',
    (   forall(( bv_modes(Modes), member(Opts, Modes), member(P, [bv_else/2, bv_then/2, bv_right/1, bv_fail_then/2]) ),
               (   bv_code(P, Opts, items(Items)),
                   nth0(I, Items, Init), bv_self_init(Init),
                   nth0(J, Items, try_me_else(_)), J > I,
                   J - I =< 2                       % a get_level at most between
               )),
        forall(( bv_modes(Modes), member(Opts, Modes),
                 member(P, [bv_both/2, bv_both_nested/2, bv_else_fails/2, bv_local/2]) ),
               (   bv_code(P, Opts, items(Items)),
                   \+ ( member(Init, Items), bv_self_init(Init) )
               ))
    ->  pass(Test)
    ;   fail_test(Test, 'init missing, misplaced, or emitted where every arm sets the variable')
    ).

%% arg/3 has an instruction of its own. A variable first seen there and read
%% after a later call needs a Y register: an X register does not outlive the
%% call.
:- dynamic user:mode/1.
user:mode(al_arg_mode(+, -)).
user:al_arg(X, Y) :- T = f(X, b), arg(1, T, Z), bv_p(X), Y = Z.
user:al_two(X, Y) :- T = f(X, b), arg(1, T, P), arg(2, T, Q), bv_p(X), bv_p(P), Y = P-Q.
user:al_nested(X, Y) :- T = f(g(X), b), arg(1, T, U), arg(1, U, Z), bv_p(X), Y = h(U, Z).
user:al_first(X, Y) :- T = f(X, b), arg(1, T, Z), bv_p(Z), bv_k(Z, Y).
user:al_last(X, Z) :- bv_p(X), T = f(X, b), arg(1, T, Z).
user:al_arg_mode(T, Y) :- arg(1, T, Z), bv_p(Z), bv_k(Z, Y).

test_wam_arg_value_kept_over_call :-
    Test = 'WAM: a value from arg/3 is kept over a later call',
    findall(P-Opts-Bad,
            ( member(P, [al_arg/2, al_two/2, al_nested/2, al_first/2, al_last/2, al_arg_mode/2]),
              bv_modes(Modes), member(Opts, Modes),
              bv_code(P, Opts, Code), al_fault(Code, Bad) ),
            Faults),
    (   Faults == []
    ->  pass(Test)
    ;   fail_test(Test, Faults)
    ).

%  What is wrong with the code of a clause without branches: it has no arg
%  instruction, or it uses an X register that was last set before a call.
al_fault(items(Items), no_arg) :-
    \+ member(arg(_, _, _), Items).
al_fault(items(Items), Fault) :-
    al_stale(Items, Fault).
al_fault(Code, Code) :- Code \= items(_).

al_stale(Items, stale(X, I)) :-
    append(_, [call(_, _)|Rest], Items),
    append(Before, [I|_], Rest),
    \+ member(call(_, _), Before),
    al_uses(I, X),
    \+ ( member(W, Before), al_sets(W, X) ).

al_uses(I, X) :- al_x_arg(I, _, X), \+ al_sets(I, X).

al_sets(I, X) :-
    al_x_arg(I, N, X),
    functor(I, Op, _),
    memberchk(Op-N, [put_variable-1, get_variable-1, set_variable-1, unify_variable-1,
                     put_structure-2, put_list-1]).

al_x_arg(I, N, X) :-
    compound(I), arg(N, I, A), ( atom(A) ; string(A) ),
    text_to_string(A, X), sub_string(X, 0, 1, _, "X"),
    sub_string(X, 1, _, 0, D), catch(number_string(_, D), _, fail).

%% The template of an aggregate and its result variable are read after the
%% aggregate's goal. When that goal calls a predicate they need Y registers,
%% also when the aggregate is the clause's first goal and the variable is not
%% in the aggregate's goal.
user:at_new(L) :- findall(f(X, _), bv_k(X, _), L).
user:at_new_twice(L) :- findall(f(X, Z, g(Z)), ( bv_p(X), bv_p(X) ), L).
user:at_bare(L) :- findall(_, bv_p(1), L).
user:at_head(H, L) :- findall(f(X, H), bv_p(X), L).
user:at_head_bare(H, L) :- findall(H, bv_p(_), L).
user:at_sum(H, S) :- aggregate_all(sum(H), bv_p(_), S).
user:at_bagof(H, L) :- bagof(f(X, H, _), bv_p(X), L).
user:at_setof(H, L) :- setof(f(X, H, _), bv_p(X), L).
user:at_nested(H, L) :- findall(M-H, findall(f(X, H, _), bv_p(X), M), L).
user:at_once(H, L) :- once(findall(f(X, H, _), bv_p(X), L)).
user:at_later(H, L) :- bv_p(H), findall(f(X, H, _), bv_p(X), L).
user:at_qualified(H, L) :- user:findall(f(X, H, _), bv_p(X), L).

test_wam_aggregate_template_kept_over_call :-
    Test = 'WAM: the template and the result of an aggregate are kept over its goal',
    findall(P-Opts-Bad,
            ( member(P, [at_new/1, at_new_twice/1, at_bare/1, at_head/2, at_head_bare/2, at_sum/2,
                         at_bagof/2, at_setof/2, at_nested/2, at_once/2, at_later/2,
                         at_qualified/2]),
              bv_modes(Modes), member(Opts0, Modes),
              Opts = [inline_bagof_setof(true)|Opts0],
              bv_code(P, Opts, Code), at_fault(Code, Bad) ),
            Faults),
    (   Faults == []
    ->  pass(Test)
    ;   fail_test(Test, Faults)
    ).

%  An aggregate starts and a call follows inside it: begin_aggregate must not
%  name an X register, and no X register from before a call is used later.
at_fault(items(Items), no_aggregate) :-
    \+ ( member(I, Items), functor(I, begin_aggregate, _) ).
at_fault(items(Items), held(X, I)) :-
    member(I, Items), functor(I, begin_aggregate, _),
    al_x_arg(I, _, X).
at_fault(items(Items), Fault) :-
    al_stale(Items, Fault).
at_fault(Code, Code) :- Code \= items(_).

:- dynamic user:art_all/1, user:art_nil/0, user:art_tail/1, user:art_same/1, user:art_count/0,
           user:art_bagof/2, user:art_setof/2, user:art_cond/1, user:art_branch/1, user:art_neg/0,
           user:art_once/1, user:art_forall/0, user:art_nested/1, user:art_hat/2, user:art_qualified/1.
user:art_all(Y) :- findall(X, bv_p(X), [Y]).
user:art_nil :- findall(X, bv_p(X), []).
user:art_tail(T) :- findall(X, bv_p(X), [_|T]).
user:art_same(X) :- findall(X, bv_p(X), [X]).
user:art_count :- aggregate_all(count, bv_p(_), 2).
user:art_bagof(K, Y) :- bagof(X, bv_k(X, K), [Y]).
user:art_setof(K, Y) :- setof(X, bv_k(X, K), [Y]).
user:art_cond(Y) :- ( findall(X, bv_p(X), [Y]) -> true ; Y = none ).
user:art_branch(Y) :- ( bv_p(1) -> findall(X, bv_p(X), [Y]) ; Y = none ).
user:art_neg :- \+ findall(X, bv_p(X), [_]).
user:art_once(Y) :- once(findall(X, bv_p(X), [Y])).
user:art_forall :- forall(bv_p(Y), findall(X, bv_p(X), [Y])).
user:art_nested(L) :- findall(K, findall(X, bv_p(X), [K]), L).
user:art_hat(K, L) :- bagof(X, Y^( bv_k(X, K), findall(Z, bv_p(Z), [Y]) ), L).
user:art_qualified(Y) :- user:findall(X, bv_p(X), [Y]).

test_wam_aggregate_term_result :-
    Test = 'WAM: a result written as a term is unified after the aggregate',
    findall(P-Opts-Bad,
            ( member(P, [art_all/1, art_nil/0, art_tail/1, art_same/1, art_count/0, art_bagof/2,
                         art_setof/2, art_cond/1, art_branch/1, art_neg/0, art_once/1, art_forall/0,
                         art_nested/1, art_hat/2, art_qualified/1]),
              bv_modes(Modes), member(Opts0, Modes),
              Opts = [inline_bagof_setof(true)|Opts0],
              bv_code(P, Opts, Code), art_fault(Code, Bad) ),
            Faults),
    (   Faults == []
    ->  pass(Test)
    ;   fail_test(Test, Faults)
    ).

%  Every aggregate with such a result (each clause above has one): its result
%  register is a new variable, and the first builtin after its end is =/2 on it.
%  Without inlined negation \+ gets its goal as a term.
art_fault(items(Items), Fault) :-
    (   member(I, Items), functor(I, begin_aggregate, _)
    ->  (   append(_, [B|After0], Items), functor(B, begin_aggregate, _), arg(3, B, R),
            append(_, [E|After], After0), functor(E, end_aggregate, 1),
            After = [put_value(R, "A1")|Load],
            append(_, [builtin_call("=/2", _)|_], Load),
            append(_, [put_variable(R, R)|Between], Items), memberchk(B, Between)
        ->  fail
        ;   Fault = not_unified
        )
    ;   \+ ( member(I, Items), term_to_atom(I, A), sub_atom(A, _, _, _, 'findall') ),
        Fault = no_aggregate
    ).
art_fault(Code, Code) :- Code \= items(_).

%  aggregate_all/3, bagof/3 and setof/3 inside a branch, a negation or another
%  aggregate are compiled in line like in a clause body, so no goal calls a
%  predicate of that name. ain_refused/2 has the ones that are not, because the
%  code in line would not do the same, in a branch and in the clause body.
:- dynamic user:ain_p/1, user:ain_q/2, user:ain_cond/1, user:ain_then/1, user:ain_else/1,
           user:ain_or/1, user:ain_once/1, user:ain_forall/0, user:ain_findall/1, user:ain_count/1,
           user:ain_bagof/1, user:ain_setof/1, user:ain_hat/1, user:ain_groups/1, user:ain_expr/1,
           user:ain_top_expr/1, user:ain_neg/0,
           user:ain_call_cut/1, user:ain_call_cut_hat/1, user:ain_call_var/2, user:ain_call_deep_var/2,
           user:ain_call_witness/1, user:ain_call_mod_var/2, user:ain_call_find_var/2,
           user:ain_top_cut/1, user:ain_top_var/2, user:ain_top_mod_var/2, user:ain_top_witness/1,
           user:ain_top_find_var/2, user:ain_top_bagof/1.
user:ain_p(1).
user:ain_q(1, 1).
user:ain_cond(X) :- ( aggregate_all(count, ain_p(_), N), N > 0 -> X = N ; X = none ).
user:ain_then(X) :- ( ain_p(1) -> aggregate_all(max(Y), ain_p(Y), X) ; X = none ).
user:ain_else(X) :- ( ain_p(2) -> X = none ; aggregate_all(bag(Y), ain_p(Y), X) ).
user:ain_or(X) :- ( ain_p(X) ; aggregate_all(min(Y), ain_p(Y), X) ).
user:ain_once(X) :- once(aggregate_all(set(Y), ain_p(Y), X)).
user:ain_forall :- forall(ain_p(X), aggregate_all(count, ain_q(X, _), 1)).
user:ain_findall(L) :- findall(N, ( ain_p(X), aggregate_all(count, ain_q(X, _), N) ), L).
user:ain_count(C) :- aggregate_all(count, ( ain_p(X), aggregate_all(sum(Y), ain_q(X, Y), 1) ), C).
user:ain_bagof(X) :- ( bagof(Y, ain_p(Y), L) -> X = L ; X = none ).
user:ain_setof(X) :- ( setof(Y, ain_p(Y), L) -> X = L ; X = none ).
user:ain_hat(X) :- ( setof(Y, K^ain_q(Y, K), L) -> X = L ; X = none ).
user:ain_groups(X) :- ( bagof(Y, ain_q(Y, _), L) -> X = L ; X = none ).
user:ain_expr(X) :- ( aggregate_all(sum(Y * 2), ain_p(Y), S) -> X = S ; X = none ).
user:ain_top_expr(S) :- aggregate_all(max(Y + 1), ain_p(Y), S).
user:ain_neg :- \+ aggregate_all(count, ain_p(_), 0).
user:ain_call_cut(X) :- ( aggregate_all(count, ( ain_p(_), ! ), N) -> X = N ; X = none ).
user:ain_call_cut_hat(X) :- ( bagof(Y, K^( ain_q(Y, K), ! ), L) -> X = L ; X = none ).
user:ain_call_var(G, X) :- ( aggregate_all(count, G, N) -> X = N ; X = none ).
user:ain_call_deep_var(G, X) :- ( aggregate_all(count, ( ain_p(_), \+ G ), N) -> X = N ; X = none ).
user:ain_call_witness(X) :- ( aggregate_all(max(Y, Z), ain_q(Y, Z), M) -> X = M ; X = none ).

user:ain_call_mod_var(G, X) :- ( aggregate_all(count, user:G, N) -> X = N ; X = none ).
user:ain_call_find_var(G, X) :- ( findall(Y, ( ain_p(Y), G ), L) -> X = L ; X = none ).
user:ain_top_cut(X) :- aggregate_all(count, ( ain_p(_), ! ), X).
user:ain_top_var(G, X) :- aggregate_all(count, G, X), ain_p(_).
user:ain_top_mod_var(G, X) :- aggregate_all(count, user:G, X).
user:ain_top_witness(X) :- aggregate_all(max(Y, Z), ain_q(Y, Z), X), ain_p(_).
user:ain_top_find_var(G, X) :- findall(_, G, X).
user:ain_top_bagof(X) :- bagof(Y, ain_p(Y), X).

ain_refused(ain_call_cut/1, aggregate_all/3-cut).
ain_refused(ain_call_cut_hat/1, bagof/3-cut).
ain_refused(ain_call_var/2, aggregate_all/3-variable).
ain_refused(ain_call_deep_var/2, aggregate_all/3-variable).
ain_refused(ain_call_mod_var/2, aggregate_all/3-variable).
ain_refused(ain_call_witness/1, aggregate_all/3-template).
ain_refused(ain_call_find_var/2, findall/3-variable).
ain_refused(ain_top_cut/1, aggregate_all/3-cut).
ain_refused(ain_top_var/2, aggregate_all/3-variable).
ain_refused(ain_top_mod_var/2, aggregate_all/3-variable).
ain_refused(ain_top_witness/1, aggregate_all/3-template).
ain_refused(ain_top_find_var/2, findall/3-variable).

ain_inline([ain_cond/1, ain_then/1, ain_else/1, ain_or/1, ain_once/1, ain_forall/0, ain_findall/1,
            ain_count/1, ain_bagof/1, ain_setof/1, ain_hat/1, ain_groups/1, ain_expr/1,
            ain_top_expr/1]).

test_wam_inner_aggregates_inline :-
    Test = 'WAM: aggregate_all, bagof and setof are compiled in line inside branches and aggregates',
    bv_modes(Modes),
    ain_inline(Inline),
    findall(P-Opts,
            ( member(Opts0, Modes), Opts = [inline_bagof_setof(true)|Opts0],
              (   member(P, Inline) ; \+ memberchk(inline_not_as_failure(false), Opts0), P = ain_neg/0 ),
              bv_code(P, Opts, Code),
              \+ ain_code(Code, inline) ),
            NotInline),
    findall(P-Opts,
            ( member(P-Opts, [ain_groups/1-[inline_bagof_setof(true), inline_inner_groups(false)],
                              ain_bagof/1-[], ain_top_bagof/1-[]]),
              bv_code(P, Opts, Code),
              \+ ain_code(Code, call) ),
            NotCall),
    (   NotInline-NotCall == []-[]
    ->  pass(Test)
    ;   fail_test(Test, NotInline-NotCall)
    ).

%  A call that the target cannot run would fail without a word. So it is an
%  error, unless the target says that it can.
test_wam_refused_aggregates :-
    Test = 'WAM: an aggregate that is not compiled in line is an error or, if the target has it, a call',
    bv_modes(Modes),
    findall(P-Opts-Got,
            ( member(Opts0, Modes), Opts = [inline_bagof_setof(true)|Opts0],
              ain_refused(P, Error), ain_error(P, Opts, Got), Got \== Error ),
            NoError),
    findall(P-Opts,
            ( member(Opts0, Modes),
              Opts = [inline_bagof_setof(true),
                      called_aggregates([aggregate_all, findall, bagof])|Opts0],
              ain_refused(P, _), bv_code(P, Opts, Code), \+ ain_code(Code, call) ),
            NotCall),
    findall(P-Got,
            ( member(P, [ain_bagof/1, ain_top_bagof/1]),
              ain_error(P, [called_aggregates([])], Got), Got \== bagof/3-not_in_line ),
            NotOption),
    (   NoError-NotCall-NotOption == []-[]-[]
    ->  pass(Test)
    ;   fail_test(Test, NoError-NotCall-NotOption)
    ).

ain_error(P, Opts, Got) :-
    catch(( wam_target:compile_predicate_to_wam(user:P, Opts, _), Got = none ), error(unsupported_aggregate(PI, Why), _),
          Got = PI-Why).

ain_code(items(Items), How) :-
    (   member(I, Items), I =.. [Op, Pred|_], memberchk(Op, [call, execute, builtin_call]),
        memberchk(Pred, ["aggregate_all/3", "findall/3", "bagof/3", "setof/3"])
    ->  How = call
    ;   member(I, Items), functor(I, begin_aggregate, _)
    ->  How = inline
    ).

%  The runtimes add up and compare what is in the register: an expression is
%  evaluated in the goal of the aggregate.
test_wam_aggregate_expression_evaluated :-
    Test = 'WAM: aggregate_all evaluates the expression of sum, max and min',
    findall(P,
            ( member(P, [ain_expr/1, ain_top_expr/1]),
              \+ ( bv_code(P, [], items(Items)),
                   append(_, [B|After], Items), functor(B, begin_aggregate, _),
                   append(Body, [end_aggregate(V)|_], After), arg(2, B, V),
                   append(_, [builtin_call("is/2", _)], Body) ) ),
            Faults),
    (   Faults == []
    ->  pass(Test)
    ;   fail_test(Test, Faults)
    ).

%  bagof/3 and setof/3 group by the free variables of their goal. The result
%  variable that stands for a term is not one of them, wherever it is in the
%  goal; the source's own variables stay. Nor is a variable that occurs only in
%  the goal of an inner findall/3 or aggregate_all/3, such as those of an
%  expression, which is a goal of its own (evaluated_aggregate/2). aw_groups/3
%  has the number of heads whose variable is a witness and SWI-Prolog's answers.
:- dynamic user:aw_p/1, user:aw_q/2, user:aw_bag/1, user:aw_set/1, user:aw_hat/1, user:aw_hat_set/1,
           user:aw_free/2, user:aw_free_set/2, user:aw_free_hat/2, user:aw_term/2, user:aw_branch/1,
           user:aw_once/1, user:aw_neg/1, user:aw_deep/1, user:aw_count/1, user:aw_two/1,
           user:aw_inner/1, user:aw_n/2, user:aw_expr/2, user:aw_expr_set/2, user:aw_expr_all/1,
           user:aw_expr_deep/1, user:aw_local/1, user:aw_local_find/1,
           user:aw_res/2, user:aw_res_set/2, user:aw_res_count/2,
           user:aw_res_bag/2, user:aw_res_deep/2, user:aw_res_hat/1, user:aw_res_out/1.
user:aw_p(a).
user:aw_p(b).
user:aw_q(a, a).
user:aw_q(b, b).
user:aw_bag(L) :- bagof(X, ( aw_p(X), findall(Y, aw_q(X, Y), [X]) ), L).
user:aw_set(L) :- setof(X, ( aw_p(X), findall(Y, aw_q(X, Y), [X]) ), L).
user:aw_hat(L) :- bagof(X, K^( aw_q(X, K), findall(Y, aw_q(X, Y), [K]) ), L).
user:aw_hat_set(L) :- setof(X, K^J^( aw_q(X, K), aw_q(K, J), findall(Y, aw_q(X, Y), [K]) ), L).
user:aw_free(K, L) :- bagof(X, ( aw_q(X, K), findall(Y, aw_q(X, Y), [K]) ), L).
user:aw_free_set(K, L) :- setof(X, ( aw_q(X, K), findall(Y, aw_q(X, Y), [K]) ), L).
user:aw_free_hat(K, L) :- bagof(X, J^( aw_q(X, K), aw_q(K, J), findall(Y, aw_q(X, Y), [J]) ), L).
user:aw_term(K, L) :- bagof(X, ( aw_p(X), findall(Y, aw_q(X, Y), [K]) ), L).
user:aw_branch(L) :- bagof(X, ( aw_p(X), ( aw_q(X, a) -> findall(Y, aw_q(X, Y), [X]) ; X = b ) ), L).
user:aw_once(L) :- bagof(X, ( aw_p(X), once(findall(Y, aw_q(X, Y), [X])) ), L).
user:aw_neg(L) :- bagof(X, ( aw_p(X), \+ findall(Y, aw_q(X, Y), []) ), L).
user:aw_deep(L) :- bagof(X, ( aw_p(X), findall(X, findall(Y, aw_q(X, Y), [X]), [X]) ), L).
user:aw_count(L) :- setof(X, ( aw_p(X), aggregate_all(count, aw_q(X, X), 1) ), L).
user:aw_two(L) :- bagof(X, ( aw_p(X), findall(Y, aw_q(X, Y), [X]), findall(Z, aw_q(X, Z), [X]) ), L).
user:aw_inner(L) :- bagof(X, ( aw_p(X), bagof(X, aw_p(X), [X]) ), L).
user:aw_n(a, 1).
user:aw_n(a, 2).
user:aw_n(b, 3).
user:aw_expr(K, L) :- F = 2, bagof(X-S, ( aw_q(X, K), aggregate_all(sum(Y * F), aw_n(X, Y), S) ), L).
user:aw_expr_set(K, L) :- F = 2, setof(S-X, ( aw_q(X, K), aggregate_all(max(Y * F), aw_n(X, Y), S) ), L).
user:aw_expr_all(L) :- F = 2, bagof(S, X^( aw_p(X), aggregate_all(sum(Y + F), aw_n(X, Y), S) ), L).
user:aw_expr_deep(L) :- bagof(X, ( aw_p(X), aggregate_all(count, aggregate_all(sum(Y * 2), aw_n(X, Y), _), 1) ), L).
user:aw_local(L) :- bagof(X, ( aw_p(X), aggregate_all(count, aw_q(X, _), 1) ), L).
user:aw_local_find(L) :- setof(X, ( aw_p(X), findall(Y, ( aw_n(X, Z), Z > 9, Y = Z ), []) ), L).
% The result of the inner aggregate is a variable that nothing else has.
user:aw_res(K, L) :- bagof(X, ( aw_p(X), findall(Y, aw_n(X, Y), K) ), L).
user:aw_res_set(K, L) :- setof(X, ( aw_p(X), findall(Y, aw_n(X, Y), K) ), L).
user:aw_res_count(K, L) :- bagof(X, ( aw_p(X), aggregate_all(count, aw_n(X, _), K) ), L).
user:aw_res_bag(K, L) :- setof(X, ( aw_p(X), bagof(Y, aw_n(X, Y), K) ), L).
user:aw_res_deep(K, L) :- bagof(X, ( aw_p(X), once(( aw_q(X, X), aggregate_all(max(Y * 2), aw_n(X, Y), K) )) ), L).
user:aw_res_hat(L) :- bagof(X, K^( aw_p(X), findall(Y, aw_n(X, Y), K) ), L).
user:aw_res_out(L) :- bagof(K, X^( aw_p(X), findall(Y, aw_n(X, Y), K) ), L).

aw_groups(aw_bag, 0, [[a, b]]).
aw_groups(aw_set, 0, [[a, b]]).
aw_groups(aw_hat, 0, [[a, b]]).
aw_groups(aw_hat_set, 0, [[a, b]]).
aw_groups(aw_free, 1, [a-[a], b-[b]]).
aw_groups(aw_free_set, 1, [a-[a], b-[b]]).
aw_groups(aw_free_hat, 1, [a-[a], b-[b]]).
aw_groups(aw_term, 1, [a-[a], b-[b]]).
aw_groups(aw_branch, 0, [[a, b]]).
aw_groups(aw_once, 0, [[a, b]]).
aw_groups(aw_neg, 0, [[a, b]]).
aw_groups(aw_deep, 0, [[a, b]]).
aw_groups(aw_count, 0, [[a, b]]).
aw_groups(aw_two, 0, [[a, b]]).
aw_groups(aw_inner, 0, [[a, b]]).
aw_groups(aw_expr, 1, [a-[a-6], b-[b-6]]).
aw_groups(aw_expr_set, 1, [a-[4-a], b-[6-b]]).
aw_groups(aw_expr_all, 0, [[7, 5]]).
aw_groups(aw_expr_deep, 0, [[a, b]]).
aw_groups(aw_local, 0, [[a, b]]).
aw_groups(aw_local_find, 0, [[a, b]]).
aw_groups(aw_res, 1, [[1, 2]-[a], [3]-[b]]).
aw_groups(aw_res_set, 1, [[1, 2]-[a], [3]-[b]]).
aw_groups(aw_res_count, 1, [1-[b], 2-[a]]).
aw_groups(aw_res_bag, 1, [[1, 2]-[a], [3]-[b]]).
aw_groups(aw_res_deep, 1, [4-[a], 6-[b]]).
aw_groups(aw_res_hat, 0, [[a, b]]).
aw_groups(aw_res_out, 0, [[[1, 2], [3]]]).

test_wam_aggregate_term_result_witnesses :-
    Test = 'WAM: bagof and setof do not group by the result variable of an inner aggregate',
    findall(P-Opts-Bad,
            ( aw_groups(P, Heads, Answers),
              (   aw_answers(P, Heads, Got), Got \== Answers, Opts = swi, Bad = Got
              ;   bv_modes(Modes), member(Opts0, Modes),
                  member(Not, [[], [inline_not_as_failure(false)]]),
                  append([inline_bagof_setof(true)|Not], Opts0, Opts),
                  Arity is Heads + 1,
                  bv_code(P/Arity, Opts, Code), aw_fault(Code, Heads, Bad)
              ) ),
            Faults),
    (   Faults == []
    ->  pass(Test)
    ;   fail_test(Test, Faults)
    ).

aw_answers(P, 0, Got) :- G =.. [P, L], findall(L, user:G, Got).
aw_answers(P, 1, Got) :- G =.. [P, K, L], findall(K-L, user:G, Got).

%  The first bagof or setof names the registers of the first Heads arguments.
aw_fault(items(Items), Heads, witnesses(Regs, Expected)) :-
    numlist(1, Heads, Is), !,
    aw_heads(Items, Is, Expected), aw_witnesses(Items, Regs), Regs \== Expected.
aw_fault(items(Items), 0, witnesses(Regs)) :- aw_witnesses(Items, Regs), Regs \== "".
aw_fault(Code, _, Code) :- Code \= items(_).

aw_heads(Items, [1], Reg) :- memberchk(get_variable(Reg, "A1"), Items).

aw_witnesses(Items, Regs) :-
    (   member(begin_aggregate(Kind, _, _, Quoted), Items), memberchk(Kind, ["bagof", "setof"])
    ->  split_string(Quoted, "", "'", [Regs])
    ;   Regs = no_aggregate
    ).

%  The binding analysis says what holds before each goal of the clause. A goal
%  that is compiled in line is one of them, and inside it a variable that was
%  unbound before it may be bound. gb_free/2 keeps the lowering.
:- dynamic user:gb_agg/2, user:gb_term/2, user:gb_ite/2, user:gb_disj/2, user:gb_in_then/2,
           user:gb_in_goal/2, user:gb_two/2, user:gb_unify/2, user:gb_free/2, user:gb_free_last/2,
           user:gb_call/2, user:gb_call_any/2, user:gb_call_in/2, user:gb_arg/2, user:gb_univ/2,
           user:gb_functor/2, user:gb_copy/2, user:gb_bag/2, user:gb_terms/2, user:gb_other/2,
           user:gb_alias/2, user:gb_inside/2, user:gb_seen/2, user:gb_new/2, user:gb_m_any/1, user:gb_m_in/1.
user:gb_agg(T, N) :- findall(X, bv_p(X), _), T = f(1), T =.. [N, _], bv_p(_).
user:gb_term(T, N) :- findall(X, bv_p(X), [T]), T =.. [N, _], bv_p(_).
user:gb_ite(T, N) :- ( bv_p(1) -> true ; true ), T = f(1), T =.. [N, _], bv_p(_).
user:gb_disj(T, N) :- ( bv_p(1) ; bv_p(2) ), T = f(1), functor(T, N, 1), bv_p(_).
user:gb_in_then(T, N) :- ( bv_p(1) -> T = f(1), T =.. [N, _] ; true ), bv_p(_).
user:gb_in_goal(T, N) :- findall(T, ( bv_p(T), T =.. [N, _] ), _), bv_p(_).
user:gb_two(T, N) :- findall(X, bv_p(X), _), findall(X, bv_p(X), _), T = f(1), T =.. [N, _].
user:gb_unify(T, N) :- bv_p(L), L = [T], T =.. [N, _], bv_p(_).
% a goal binds T inside one of its arguments
user:gb_call(T, N) :- bv_p(f(T)), T =.. [N, _], bv_p(_).
user:gb_call_any(T, N) :- gb_m_any(T), T =.. [N, _], bv_p(_).
user:gb_call_in(T, N) :- gb_m_in(f(T)), T =.. [N, _], bv_p(_).
user:gb_arg(T, N) :- arg(1, f(T), g(1)), T =.. [N, _], bv_p(_).
user:gb_univ(T, N) :- bv_p(X), X =.. [_, T], T =.. [N, _], bv_p(_).
user:gb_functor(T, N) :- functor(f(1), T, _), functor(T, N, 1), bv_p(_).
user:gb_copy(T, N) :- copy_term(f(g(1)), f(T)), T =.. [N, _], bv_p(_).
user:gb_bag(T, N) :- bagof(X, bv_p(X-T), _), T =.. [N, _], bv_p(_).
user:gb_terms(T, N) :- f(T) = f(g(1)), T =.. [N, _], bv_p(_).
user:gb_alias(T, N) :- T = U, var(T), U = f(1), T =.. [N, _], bv_p(_).
user:gb_inside(T, N) :- S = g(T), var(T), S =.. [g, f(1)], T =.. [N, _], bv_p(_).
user:gb_seen(T, N) :- bv_p(N), T =.. [N, _], bv_p(_).
user:gb_new(T, N) :- bv_p(X), X > 1, T =.. [N, _], bv_p(_).
user:gb_other(T, N) :- bv_p(f(_)), \+ bv_p(f(T)), T =.. [N, _], bv_p(_).
user:gb_free(T, N) :- findall(X, bv_p(X), _), T =.. [N, _], bv_p(_).
user:gb_free_last(T, N) :- ( bv_p(1) -> true ; true ), T =.. [N, _].

test_wam_binding_context_after_construct :-
    Test = 'WAM: the binding state of a goal after or inside a construct',
    Names = [gb_agg, gb_term, gb_ite, gb_disj, gb_in_then, gb_in_goal, gb_two, gb_unify, gb_free,
             gb_free_last, gb_call, gb_call_any, gb_call_in, gb_arg, gb_univ, gb_functor, gb_copy,
             gb_bag, gb_terms, gb_alias, gb_inside, gb_seen, gb_new, gb_other],
    findall(D, ( member(P, Names), D =.. [P, -, +] ), Modes),
    setup_call_cleanup(
        maplist([M, Ref]>>assertz(user:mode(M), Ref), [gb_m_any(?), gb_m_in(+)|Modes], Refs),
        findall(Opts-P, ( member(Opts, [[put_structure_dyn(true), inline_bagof_setof(true)],
                                        [inline_bagof_setof(true)]]),
                          member(P, Names), wam_target:compile_predicate_to_wam(user:P/2, Opts, Code),
                          sub_string(Code, _, _, _, "put_structure_dyn") ), Lowered0),
        maplist(erase, Refs)),
    findall(P, ( member([O|_]-P, Lowered0), O == put_structure_dyn(true) ), Lowered),
    (   Lowered == [gb_free, gb_free_last, gb_new, gb_other], same_length(Lowered0, Lowered)
    ->  pass(Test)
    ;   fail_test(Test, Lowered)
    ).

:- dynamic user:nc_or/2, user:nc_and/2, user:nc_then/2, user:nc_deep/2, user:nc_fail/2, user:nc_neg/1,
           user:nc_once/2, user:nc_user/2, user:nc_branch/2, user:nc_disj/2, user:nc_inner_cond/2,
           user:nc_inner_neg/2, user:nc_plain/1.
user:nc_or(X, Y) :- ( ( X = 1 ; X = 2, ! ) -> Y = a ; Y = b ).
user:nc_and(X, Y) :- ( ( X = 1 ; ( X = 2, ! ), bv_p(X) ) -> Y = a ; Y = b ).
user:nc_then(X, Y) :- ( ( X > 1 -> ! ; X = 0 ) -> Y = a ; Y = b ).
user:nc_deep(X, Y) :- ( ( X = 1 ; ( X > 1 -> ( bv_p(X) ; ! ) ; true ) ) -> Y = a ; Y = b ).
user:nc_fail(_, Y) :- ( ( ( !, fail ) ; true ) -> Y = then_branch ; Y = else_branch ).
user:nc_neg(X) :- \+ ( ( X = 1 ; X = 2, ! ), bv_p(X) ).
user:nc_once(X, Y) :- once(( X = 1 ; bv_p(X), ! )), Y = X.
user:nc_branch(X, Y) :- ( bv_p(X) -> !, Y = a ; Y = b ).
user:nc_disj(X, Y) :- ( bv_p(X), ! ; X = 3 ), Y = X.
user:nc_inner_cond(X, Y) :- ( ( ( bv_p(X), ! -> true ; X = 3 ) ; X = 4 ) -> Y = a ; Y = b ).
user:nc_inner_neg(X, Y) :- ( ( \+ ( bv_p(X), ! ) ; X = 4 ) -> Y = a ; Y = b ).
user:nc_plain(X) :- ( bv_p(X) ; X = 3 ), !.
% SWI stores user:! as !, so the qualified cuts are given as clause terms.
nc_qualified([(nc_user(X, Y) :- ( ( X = 1 ; X = 2, user:! ) -> Y = a ; Y = b )),
              (nc_user(X, Y) :- ( ( X = 1 ; X = 2, user:user:! ) -> Y = a ; Y = b )),
              (nc_user(X, Y) :- ( ( X = 1 ; user:( X = 2, user:! ) ) -> Y = a ; Y = b )),
              (nc_user(X, Y) :- ( user:( X = 1 ; X = 2, ! ) -> Y = a ; Y = b ))]).

test_wam_nested_cut_is_local_to_condition :-
    Test = 'WAM: a cut nested in a condition is local to it, one in a branch is the clause\'s',
    nc_qualified(Clauses),
    append([nc_or/2, nc_and/2, nc_then/2, nc_deep/2, nc_fail/2, nc_neg/1, nc_once/2,
            nc_inner_cond/2, nc_inner_neg/2], Clauses, Local),
    findall(P, ( member(P, Local),
                 \+ ( bv_code(P, [ite_use_y_level(true)], items(Items)), nc_local(Items),
                      \+ ( member(call(C, _), Items), \+ text_to_string(C, "bv_p/1") ) ) ), Bad1),
    findall(P-Opts, ( member(P, [nc_branch/2, nc_disj/2, nc_plain/1]),
                      member(Opts, [[], [ite_use_y_level(true)]]),
                      \+ ( bv_code(P, Opts, items(Items)), member(I, Items), nc_clause_cut(I) ) ), Bad2),
    append(Bad1, Bad2, Bad),
    (   Bad == []
    ->  pass(Test)
    ;   fail_test(Test, Bad)
    ).

% Every cut of the source is a cut Yn whose level was taken after the
% construct's own choice point, and none is the clause's. Several runtimes
% give a get_level directly before a try_me_else to the choice point pushed
% there, so its level must not be cut to after that one's else label.
nc_local(Items) :-
    \+ ( member(I, Items), nc_clause_cut(I) ),
    \+ ( append(_, [get_level(L), try_me_else(Else)|Rest], Items),
         append(_, [label(Else)|Gone], Rest), member(cut(L), Gone) ),
    append(_, [try_me_else(_), get_level(Y)|After], Items),
    member(cut(Y), After), !.

nc_clause_cut(builtin_call(B, _)) :- text_to_string(B, "!/0").

%% Run all tests
% once/1 and forall/2 expand to an if-then-else, whose condition can be a
% variable. That is a goal of its own, call/1.
test_wam_variable_goal_in_construct :-
    Test = 'WAM: a variable goal in once/1 and forall/2 is call/1',
    setup_call_cleanup(
        ( assertz((user:var_goal_once(G) :- once(G))),
          assertz((user:var_goal_forall(G, T) :- forall(G, T))) ),
        (   forall(( member(PI-Calls, [var_goal_once/1-1, var_goal_forall/2-2]),
                     member(Options, [[], [ite_use_y_level(true)]]) ),
                   ( compile_predicate_to_wam(PI, Options, Code),
                     findall(x, sub_atom(Code, _, _, _, 'call call/1, 1'), Xs),
                     length(Xs, Calls) ))
        ->  pass(Test)
        ;   fail_test(Test, 'no call/1 for the variable')
        ),
        ( retractall(user:var_goal_once(_)), retractall(user:var_goal_forall(_, _)) )).

run_tests :-
    format('~n========================================~n'),
    format('WAM Target Test Suite~n'),
    format('========================================~n~n'),
    
    test_wam_facts,
    test_wam_single_clause,
    test_wam_recursion,
    test_wam_put_structure,
    test_wam_nested_put_structure,
    test_wam_compound_head,
    test_wam_module,
    test_wam_items_native_single_fact,
    test_wam_items_native_simple_tail_call,
    test_wam_items_native_multi_goal_rule,
    test_wam_items_native_simple_builtin,
    test_wam_items_native_compound_body_arg,
    test_wam_items_native_nested_compound_body_arg,
    test_wam_items_native_list_body_arg,
    test_wam_items_compound_arg_legacy_order_fallback,
    test_wam_items_native_linear_fact_clauses,
    test_wam_items_native_linear_rule_clauses,
    test_wam_items_native_switch_on_constant_index,
    test_wam_items_native_switch_on_constant_fallthrough_index,
    test_wam_items_native_switch_on_constant_a2_index,
    test_wam_items_native_switch_on_constant_a2_fallthrough_index,
    test_wam_items_a2_structure_term_indexes_still_bridge,
    test_wam_multi_clause_findall_emits_allocate,
    test_wam_aggregate_bound_template_not_reinitialised,
    test_wam_bare_negation_emits_allocate,
    test_wam_nested_negation_emits_allocate,
    test_wam_shared_var_emission_order,
    test_wam_swap_skips_intervening_write,
    test_wam_branch_var_value_is_path_local,
    test_wam_branch_maps_not_unified,
    test_wam_arg_value_kept_over_call,
    test_wam_aggregate_template_kept_over_call,
    test_wam_aggregate_term_result,
    test_wam_inner_aggregates_inline,
    test_wam_refused_aggregates,
    test_wam_aggregate_expression_evaluated,
    test_wam_aggregate_term_result_witnesses,
    test_wam_binding_context_after_construct,
    test_wam_branch_vars_set_on_every_path,
    test_wam_branch_var_init_place,
    test_wam_branch_var_check_fails_closed,
    test_wam_nested_cut_is_local_to_condition,
    test_wam_variable_goal_in_construct,
    test_wam_xreg_not_reused_within_clause,
    test_wam_sole_negation_frame_gate,
    test_wam_a2_indexing,
    test_wam_mixed_mode_a1_indexing,
    test_wam_mixed_mode_a2_indexing,

    format('~n========================================~n'),
    (   test_failed
    ->  format('Some tests FAILED~n'),
        format('========================================~n'),
        halt(1)
    ;   format('All tests passed~n'),
        format('========================================~n')
    ).

:- initialization(run_tests, main).
