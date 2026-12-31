:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
%
% What the Elixir, Haskell and Scala WAM targets decide about a cut before any
% code runs: which predicates may fork or lower, and which choice point each
% commit names. What the generated code answers is checked by the clause_cut,
% cut_caller, goal_cut and cond_cut programs in wam_conformance_fixtures.pl.
%
% Usage: swipl -g run_tests -t halt tests/test_wam_clause_cut_scope.pl

:- use_module(library(plunit)).
:- use_module('../src/unifyweaver/core/purity_certificate', [cut_prunes_clauses/1, name_effects/2,
                                                                 analyze_predicate_purity/2]).
:- use_module('../src/unifyweaver/targets/wam_target', [compile_predicate_to_wam/3]).
:- use_module('../src/unifyweaver/targets/wam_elixir_utils', [elixir_scope_cuts/4]).
:- use_module('../src/unifyweaver/targets/wam_elixir_lowered_emitter', [tier2_purity_eligible/3, lower_predicate_to_elixir/4]).
:- use_module('../src/unifyweaver/targets/wam_haskell_lowered_emitter', [wam_haskell_lowerable/3]).
:- use_module('../src/unifyweaver/targets/wam_scala_lowered_emitter', [wam_scala_lowerable/3]).

:- dynamic user:ccs_first/2, user:ccs_branch/2, user:ccs_last/2, user:ccs_local/1,
           user:ccs_plain/1, user:ccs_neg/1, user:ccs_ite/2, user:ccs_condcut/2,
           user:ccs_spelled/1, user:ccs_ifcut/2, user:ccs_forced/2.
user:ccs_first(X, a) :- X > 1, !.
user:ccs_first(_, b).
user:ccs_branch(X, Y) :- ( X > 1 -> !, Y = a ; Y = b ).
user:ccs_branch(_, c).
user:ccs_last(1, a).
user:ccs_last(X, b) :- X > 1, !.
user:ccs_local(X) :- \+ ( X > 1, ! ).
user:ccs_local(X) :- ( X > 1, ! -> true ; true ).
user:ccs_local(5).
user:ccs_plain(a).
user:ccs_plain(b).
:- dynamic user:ccs_plain3/1.
user:ccs_plain3(a).
user:ccs_plain3(b).
user:ccs_plain3(X) :- X = c.
user:ccs_neg(X) :- \+ X > 1.
user:ccs_neg(7).
user:ccs_ite(X, Y) :- ( X > 1 -> Y = a ; Y = b ).
user:ccs_condcut(X, Y) :- ( X > 1, ! -> Y = a ; Y = b ).
user:ccs_spelled(X) :- ( X > 1, !, fail ; true ).
user:ccs_spelled(7).
user:ccs_ifcut(X, Y) :- ( X > 1 -> !, Y = a ; Y = b ).

% Labels inside a clause: an if-then-else, a disjunction, \+ and once/1.
user:ccs_arms(_, z).
user:ccs_arms(X, Y) :- ( X > 1 -> Y = a ; Y = b ).
user:ccs_arms(_, c).
user:ccs_either(_, Y) :- ( Y = 1 ; Y = 2 ; Y = 3 ).
user:ccs_unless(X, a) :- \+ X = 1.
user:ccs_unless(_, b).
user:ccs_unless(_, c).
user:ccs_once(_, Y) :- once(ccs_plain3(Y)).
user:ccs_once(_, b).
user:ccs_once(_, c).
% None inside a clause; the WAM has switch instructions for the last two.
user:ccs_calls(X, Y) :- X = 1, ccs_plain3(Y).
user:ccs_calls(X, Y) :- X = 2, findall(Z, ccs_plain3(Z), Y).
user:ccs_calls(X, Y) :- X = 3, Y = d.
:- dynamic user:ccs_indexed/2, user:ccs_mixed/2, user:ccs_two/2.
user:ccs_two(1, a).
user:ccs_two(2, b).
user:ccs_indexed(1, Y) :- Y = a.
user:ccs_indexed(1, Y) :- Y = b.
user:ccs_indexed(2, Y) :- Y = c.
user:ccs_mixed(a(_), 1).
user:ccs_mixed([_|_], 2).
user:ccs_mixed([], 3).
user:ccs_mixed(b, X) :- X = 4.

user:ccs_forced(_, a).
user:ccs_forced(X, b) :- X > 1, !.
user:ccs_forced(_, c).
:- dynamic clause_body_analysis:order_independent/1.
clause_body_analysis:order_independent(user:ccs_forced/2).

% Calls with and without a `!` still to come.
:- dynamic user:ccs_seq/2, user:ccs_then/2, user:ccs_else/2, user:ccs_way/2,
           user:ccs_other/2, user:ccs_inner/2, user:ccs_outer/2, user:ccs_nocut/2.
user:ccs_seq(X, Y) :- ccs_plain3(X), X \= a, ccs_plain3(Y), !, ccs_plain(X), ccs_plain(Y), X = Y.
user:ccs_then(X, Y) :- ccs_plain3(Y), ( X > 1 -> ! ; true ).
user:ccs_else(X, Y) :- ccs_plain3(Y), ( X > 1 -> true ; X < 0 -> true ; ! ).
user:ccs_way(X, Y) :- ( X > 1 -> ccs_plain3(Y), Y = a ; ccs_plain3(Y), ! ).
user:ccs_other(X, Y) :- ccs_plain3(Y), X = 1.
user:ccs_other(X, Y) :- ccs_plain3(Y), X = 2, !.
user:ccs_inner(X, L) :- ccs_plain3(X), findall(Y, ( ccs_plain3(Y), ! ), L).
user:ccs_outer(X, L) :- ccs_plain3(X), findall(Y, ( ccs_plain3(Y), Y \= a ), L), !.
user:ccs_nocut(X, Y) :- ccs_plain3(X), ccs_plain3(Y), X = Y.
% Side effects: in an arm, in a predicate that the clause calls, in a goal.
user:cse_say(X) :- write(X).
user:cse_goal(X, write(X)).
user:cse_arm(X) :- ( ccs_plain(X) -> write(X) ; true ).
user:cse_arm(b).
user:cse_arm(c).
user:cse_said(a) :- cse_say(a).
user:cse_said(b).
user:cse_said(c).
user:cse_nested(X) :- findall(Y, ( ccs_plain(Y), nl ), X).
user:cse_nested(b).
user:cse_nested(c).
user:cse_meta(X) :- cse_goal(X, G), call(G).
user:cse_meta(b).
user:cse_meta(c).
user:cse_seq(X, Y) :- ccs_plain3(X), write(X), ccs_plain3(Y), X = Y.
user:cse_tail(X) :- ccs_plain3(X), cse_say(X).
user:cse_else(X, Y) :- ( X > 1 -> ccs_plain3(Y) ; write(X), Y = b ).
user:cse_either(X) :- ( ccs_plain3(X), X = b ; nl, X = c ).
user:cse_before(X) :- cse_say(x), ccs_plain3(X), X = b.
user:cse_inner(X, L) :- ccs_plain3(X), findall(Y, ( ccs_plain3(Y), nl ), L).
user:cse_outer(L) :- findall(Y, ( ccs_plain3(Y), Y = b ), L), nl.
user:cse_not(X) :- ccs_plain3(X), \+ ( write(X), fail ).
user:cse_unknown(X, G) :- ccs_plain3(X), call(G), ccs_plain3(X), X = a.
user:cse_pure(X, Y) :- ccs_plain3(X), \+ X = a, ccs_plain3(Y), X = Y.
% A predicate that is not in user, called by one that has a side effect.
user:cse_elsewhere(X) :- cse_say(x), ccs_plain3(X), cse_mod:cse_hidden(X).
cse_mod:cse_hidden(X) :- write(X).
user:cse_declared(X) :- ccs_plain3(X), write(X).
clause_body_analysis:order_independent(user:cse_declared/1).
user:cse_settled(X, G) :- ccs_plain3(X), call(G).
clause_body_analysis:order_independent(user:cse_settled/2).
user:cse_loud(a).
user:cse_loud(b).
user:cse_loud(X) :- cse_say(X).
clause_body_analysis:order_independent(user:cse_loud/1).
user:cse_quiet(a, _).
user:cse_quiet(b, _).
user:cse_quiet(_, G) :- call(G).
clause_body_analysis:order_independent(user:cse_quiet/2).
user:cse_throws(a).
user:cse_throws(b).
user:cse_throws(X) :- ccs_plain(X), throw(X).
clause_body_analysis:order_independent(user:cse_throws/1).
user:cse_sure(a).
user:cse_sure(b).
user:cse_sure(X) :- cse_missing(X).
clause_body_analysis:order_independent(user:cse_sure/1).
user:cse_calls(a).
user:cse_calls(b).
user:cse_calls(X) :- call(ccs_plain, X), X \== c.
user:cse_then(X, L) :- ccs_plain3(X), findall(Y, ccs_plain(Y), L), \+ X = c.
% The same names in user and in a module, with and without an effect.
:- dynamic cse_mod:cse_caller/1, cse_mod:cse_twin/1, cse_mod:cse_three/1, cse_mod:cse_clean/1.
user:cse_twin(_).
user:cse_caller(X) :- ccs_plain3(X), cse_twin(X).
user:cse_three(a).
user:cse_three(b).
user:cse_three(X) :- cse_twin(X).
user:cse_clean(a).
user:cse_lost(_).
user:cse_lone(_).
user:cse_miss(_).
:- dynamic cse_mod:cse_lost/1, cse_mod:cse_miss/1.
:- assertz(cse_mod:cse_lost(a)), assertz(cse_mod:cse_lost(b)),
   assertz(cse_mod:( cse_lost(X) :- cse_missing(X) )),
   assertz(cse_mod:( cse_miss(X) :- ccs_plain3(X), cse_missing(X) )).
clause_body_analysis:order_independent(user:cse_gone/1).
:- assertz(cse_mod:( cse_twin(X) :- write(X) )),
   assertz(cse_mod:( cse_caller(X) :- ccs_plain3(X), cse_twin(X) )),
   assertz(cse_mod:( cse_three(a) :- write(a) )), assertz(cse_mod:cse_three(b)), assertz(cse_mod:cse_three(c)),
   forall(member(X, [a, b, c]), assertz(cse_mod:cse_clean(X))).

% Goals that are only known at run time.
:- dynamic user:ccs_goal/2, user:ccs_meta1/1, user:ccs_meta2/1, user:ccs_meta3/1, user:ccs_meta4/1.
user:ccs_goal(Y, ccs_plain3(Y)).
user:ccs_meta1(Y) :- ccs_goal(Y, G), call(G), !.
user:ccs_meta2(Y) :- ccs_goal(Y, G), catch(G, _, true), !.
user:ccs_meta3(Y) :- ccs_goal(Y, G), _^G, !.
user:ccs_meta4(Y) :- ccs_goal(Y, G), G, !.

wam(PI0, Opts, Text) :-
    ( PI0 = _:_ -> PI = PI0 ; PI = user:PI0 ),
    compile_predicate_to_wam(PI, Opts, Text0),
    format(string(Text), "~w", [Text0]).

scoped(PI, Opts, Text) :-
    wam(PI, Opts, Text0),
    elixir_scope_cuts(PI, Text0, Opts, Text).

count(Text, Sub, N) :-
    findall(x, sub_string(Text, _, _, _, Sub), Xs),
    length(Xs, N).

forks(PI0, Opts, N) :-
    wam(PI0, Opts, Text),
    strip_module(PI0, _, PI),
    once(lower_predicate_to_elixir(PI, Text, [module_name('M') | Opts], Code)),
    assertion(count(Code, "in_forkable_aggregate_frame?", N)).

% What the lowered code notes before each call, in the order of the calls. The
% body of a clause that has a label of its own is in the code twice.
cuts_ahead(PI0, Opts, Notes) :-
    wam(PI0, Opts, Text),
    strip_module(PI0, _, PI),
    once(lower_predicate_to_elixir(PI, Text, [module_name('M'), intra_query_parallel(false) | Opts], Code)),
    Call = "note_order_ahead(state, ",
    findall(Note,
            ( sub_string(Code, B, L, _, Call), At is B + L,
              sub_string(Code, At, 4, _, Arg),
              ( Arg == "true" -> Note = yes ; Note = no ) ),
            Notes).

switch_only(Switch, Allocate, Code) :-
    format(string(Text),
           "p/2:\n    ~w\n    proceed\nL_x:\n~w    call q/1, 1\n    builtin_call !/0, 0\n    proceed\n",
           [Switch, Allocate]),
    once(lower_predicate_to_elixir(p/2, Text, [module_name('M'), ite_use_y_level(true),
                                               intra_query_parallel(false)], Code)).

:- begin_tests(wam_clause_cut_scope).

% --- clauses that must run in order ------------------------------------

test(prunes, [forall(member(PI, [ccs_first/2, ccs_branch/2, user:ccs_spelled/1]))]) :-
    once(cut_prunes_clauses(PI)).
test(prunes_nothing, [forall(member(PI, [ccs_last/2, ccs_local/1, ccs_plain/1, ccs_ifcut/2,
                                         ccs_undefined/3]))]) :-
    \+ cut_prunes_clauses(PI).
test(tier2_refuses_pruning_cut) :-
    \+ tier2_purity_eligible(ccs_first, 2, _).
test(declaration_does_not_override_a_cut) :-
    \+ tier2_purity_eligible(ccs_forced, 2, _),
    wam(ccs_forced/2, [ite_use_y_level(true)], Text),
    once(lower_predicate_to_elixir(ccs_forced/2, Text, [module_name('M'), ite_use_y_level(true)], Code)),
    assertion(count(Code, "in_forkable_aggregate_frame?", 0)),
    wam(ccs_plain3/1, [ite_use_y_level(true)], Text3),
    once(lower_predicate_to_elixir(ccs_plain3/1, Text3, [module_name('M'), ite_use_y_level(true)], Code3)),
    assertion(count(Code3, "in_forkable_aggregate_frame?", 1)).
test(tier2_keeps_plain_clauses) :-
    once(tier2_purity_eligible(ccs_plain, 1, _)).
% Elixir forks a predicate under findall/3 only when its labels are its
% clauses. Each of these is pure, so nothing else stops the fork.
test(tier2_refuses_labels_inside_a_clause,
     [forall(( member(PI, [ccs_ite/2, ccs_arms/2, ccs_either/2, ccs_unless/2, ccs_once/2]),
               member(Opts, [[], [ite_use_y_level(true)]]) ))]) :-
    PI = Name/Arity,
    once(tier2_purity_eligible(Name, Arity, _)),
    forks(PI, Opts, 0).
test(tier2_forks_clauses,
     [forall(( member(PI, [ccs_plain3/1, ccs_indexed/2, ccs_mixed/2, ccs_calls/2]),
               member(Opts, [[], [ite_use_y_level(true)]]) ))]) :-
    forks(PI, Opts, 1).
% The branches are the clauses. The label that a clause has for its body, and
% the indexing in front of the first one, do not make or enter another branch.
test(tier2_one_branch_per_clause,
     [forall(( member(PI-N, [ccs_plain3/1-3, ccs_indexed/2-3, ccs_mixed/2-4, ccs_calls/2-3,
                             ccs_two/2-0]),
               member(Opts, [[], [ite_use_y_level(true)]]) ))]) :-
    wam(PI, Opts, Text),
    once(lower_predicate_to_elixir(PI, Text, [module_name('M') | Opts], Code)),
    assertion(count(Code, "_branch/1", N)),
    assertion(count(Code, "_branch(state) do", N)),
    assertion(count(Code, "_branch(%{", 0)).
% How a branch may end is in the runtime, for both wrappers.
test(tier2_wrappers_share_the_fan_out, [forall(member(Opts, [[], [runtime_cost_probe(1)]]))]) :-
    wam(ccs_plain3/1, Opts, Text),
    once(lower_predicate_to_elixir(ccs_plain3/1, Text, [module_name('M') | Opts], Code)),
    assertion(count(Code, "WamRuntime.run_branches(branches, branch_state)", 1)),
    assertion(count(Code, "branches = [", 1)),
    assertion(count(Code, "|> Task.", 0)).

% A `!` after a call drops the clauses that the callee has left, so Elixir may
% not have given them to branches. Only the way from the call to the end of its
% clause, or of the findall/3 goal that it is in, counts.
test(cut_ahead_of_a_call,
     [forall(( member(PI-Notes, [ ccs_seq/2-[yes, yes, no, no], ccs_then/2-[yes],
                                  ccs_else/2-[yes], ccs_way/2-[no, yes],
                                  ccs_other/2-[no, yes, yes], ccs_inner/2-[no, yes],
                                  ccs_outer/2-[yes, no], ccs_nocut/2-[],
                                  ccs_meta1/1-[yes, yes], ccs_meta2/1-[yes, yes],
                                  ccs_meta3/1-[yes, yes], ccs_meta4/1-[yes, yes] ]),
               member(Opts, [[], [ite_use_y_level(true)]]) ))]) :-
    cuts_ahead(PI, Opts, Got),
    assertion(Got == Notes).

% The note goes into the frame on top, so the clause has to have one.
test(cut_ahead_needs_a_frame, throws(error(wam_elixir_call_without_frame(_), _))) :-
    wam(ccs_seq/2, [ite_use_y_level(true)], Text0),
    split_string(Text0, "\n", "", Lines0),
    exclude([L]>>sub_string(L, _, _, _, "allocate"), Lines0, Lines),
    atomic_list_concat(Lines, '\n', Text),
    lower_predicate_to_elixir(ccs_seq/2, Text, [module_name('M'), ite_use_y_level(true)], _).
% Also when only an indexing instruction leads to the call.
test(cut_ahead_needs_a_frame_after_a_switch,
     [forall(member(Switch, ["switch_on_constant a:L_x", "switch_on_constant_a2 a:default b:L_x",
                             "switch_on_constant_fallthrough a:L_x", "switch_on_structure f/1:L_x",
                             "switch_on_term 1 a:L_x 0 none", "switch_on_term 0 1 f/1:L_x none",
                             "switch_on_term_a2 0 0 L_x"])),
      throws(error(wam_elixir_call_without_frame(_), _))]) :-
    switch_only(Switch, "", Code),
    assertion(Code == none).
test(cut_ahead_with_a_frame_after_a_switch) :-
    switch_only("switch_on_constant a:L_x", "    allocate\n", Code),
    assertion(count(Code, "note_order_ahead(state, true)", 1)).

% --- side effects --------------------------------------------------------

% A clause with a side effect, wherever it is, keeps the clauses in order.
test(tier2_refuses_effects, [forall(member(PI, [cse_arm/1, cse_said/1, cse_nested/1, cse_meta/1]))]) :-
    PI = Name/Arity,
    \+ tier2_purity_eligible(Name, Arity, _),
    forks(PI, [ite_use_y_level(true)], 0).
% After a call, a side effect counts like a `!`. One that comes before the call
% does not, and neither does one in another arm: a call in the left arm of a
% disjunction never forks, because of the choice point for the right one.
test(effect_ahead_of_a_call,
     [forall(( member(PI-Notes, [ cse_seq/2-[yes, no], cse_tail/1-[yes], cse_else/2-[no],
                                  cse_either/1-[no], cse_before/1-[no, no], cse_inner/2-[yes, yes],
                                  cse_outer/1-[no], cse_not/1-[yes], cse_unknown/2-[yes, no, no],
                                  cse_elsewhere/1-[yes, yes], cse_pure/2-[], cse_declared/1-[yes], cse_settled/2-[] ]),
               member(Opts, [[], [ite_use_y_level(true)]]) ))]) :-
    cuts_ahead(PI, Opts, Got),
    assertion(Got == Notes).

% Every builtin of the WAM targets is in one of the lists of
% purity_certificate.pl: it may do something that another goal can see, or it is
% free of effects. A new one has to be put into one of them.
test(every_builtin_is_classified) :-
    findall(F/A, ( clause(wam_target:is_builtin_pred(F, A), true),
                   name_effects(F/A, Effects), memberchk(unknown(not_known(_)), Effects) ), New),
    assertion(New == []).

% The code that is lowered decides, not a predicate of the same name in user
% that is pure: the emitter gets a name without a module.
test(effect_ahead_in_another_module, [forall(member(Opts, [[], [ite_use_y_level(true)]]))]) :-
    once(( analyze_predicate_purity(cse_caller/1, purity_cert(pure, _, _, _)) )),
    cuts_ahead(cse_mod:cse_caller/1, Opts, Got),
    assertion(Got == [yes]).
test(tier2_refuses_effects_of_another_module, [forall(member(Opts, [[], [ite_use_y_level(true)]]))]) :-
    once(( analyze_predicate_purity(cse_three/1, purity_cert(pure, _, _, _)) )),
    forks(cse_mod:cse_three/1, Opts, 0),
    forks(cse_mod:cse_clean/1, Opts, 1).
% Also when only a declaration is left to look at.
test(tier2_refuses_effects_in_the_code) :-
    wam(cse_mod:cse_three/1, [ite_use_y_level(true)], Text0),
    atomic_list_concat(Parts, cse_three, Text0), atomic_list_concat(Parts, cse_gone, Text),
    once(lower_predicate_to_elixir(cse_gone/1, Text, [module_name('M'), ite_use_y_level(true)], Code)),
    assertion(count(Code, "in_forkable_aggregate_frame?", 0)).
% The certificate of a pure twin settles which goal a call/1 gets, and nothing
% else: not a called name that nobody knows. A declaration does settle that.
test(missing_callee_is_not_settled, [forall(member(Opts, [[], [ite_use_y_level(true)]]))]) :-
    once(( analyze_predicate_purity(cse_lost/1, purity_cert(pure, _, _, _)) )),
    forks(cse_mod:cse_lost/1, Opts, 0),
    once(( analyze_predicate_purity(cse_miss/1, purity_cert(pure, _, _, _)) )),
    cuts_ahead(cse_mod:cse_miss/1, Opts, Got),
    assertion(Got == [yes]),
    forks(cse_sure/1, Opts, 1).
% The same when the code is of no predicate in the program: only the pure twin,
% cse_lone/1, is there to look at.
test(missing_callee_in_other_code, [forall(member(Opts, [[], [ite_use_y_level(true)]]))]) :-
    once(( analyze_predicate_purity(cse_lone/1, purity_cert(pure, _, _, _)) )),
    forall(member(Name-Forks-Marks, [cse_lost-0-0, cse_miss-0-1, cse_clean-1-0]),
           ( wam(cse_mod:Name/1, Opts, Text0),
             atomic_list_concat(Parts, Name, Text0), atomic_list_concat(Parts, cse_lone, Text),
             once(lower_predicate_to_elixir(cse_lone/1, Text, [module_name('M') | Opts], Code)),
             assertion(count(Code, "in_forkable_aggregate_frame?", Forks)),
             assertion(count(Code, "note_order_ahead(state, true)", Marks)) )).
% A goal that the source shows to be harmless leaves the fork as it is.
test(known_goal_of_a_meta_call, [forall(member(Opts, [[], [ite_use_y_level(true)]]))]) :-
    forks(cse_calls/1, Opts, 1),
    cuts_ahead(cse_then/2, Opts, Got),
    assertion(Got == []).
% A declaration does not hide an effect, and throw/1 is one. It does settle a call/1.
test(declaration_does_not_override_an_effect) :-
    forks(cse_loud/1, [ite_use_y_level(true)], 0),
    forks(cse_throws/1, [ite_use_y_level(true)], 0),
    forks(cse_quiet/2, [ite_use_y_level(true)], 1).

% --- the choice point each Elixir commit names --------------------------

test(negation_commit_is_local, [forall(member(Opts, [[], [ite_use_y_level(true)]]))]) :-
    scoped(ccs_neg/1, Opts, Text),
    assertion(count(Text, "cut_to_guard", 1)),
    assertion(count(Text, "!/0", 0)),
    assertion(count(Text, "get_level", 0)).
test(ite_commit_is_local, [forall(member(Opts, [[], [ite_use_y_level(true)]]))]) :-
    scoped(ccs_ite/2, Opts, Text),
    assertion(count(Text, "cut_to_guard", 1)),
    assertion(count(Text, "cut_ite", 0)).
test(clause_cut_stays, [forall(member(PI, [ccs_first/2, ccs_branch/2, ccs_ifcut/2]))]) :-
    scoped(PI, [ite_use_y_level(true)], Text),
    assertion(count(Text, "!/0", 1)).
test(cut_in_condition_keeps_its_guard) :-
    scoped(ccs_condcut/2, [ite_use_y_level(true)], Text),
    assertion(count(Text, "cut_above_guard", 1)),
    assertion(count(Text, "cut_to_guard", 1)),
    assertion(count(Text, "!/0", 0)).
test(spelled_out_negation_is_a_clause_cut) :-
    scoped(ccs_spelled/1, [ite_use_y_level(true)], Text),
    assertion(count(Text, "!/0", 1)),
    assertion(count(Text, "cut_to_guard", 0)).
test(spelled_out_negation_in_legacy_text, throws(error(wam_elixir_ambiguous_cut(ccs_spelled/1), _))) :-
    scoped(ccs_spelled/1, [], _).
test(legacy_negation_without_clauses, throws(error(wam_elixir_ambiguous_cut(ccs_unseen/1), _))) :-
    wam(ccs_neg/1, [], Text),
    elixir_scope_cuts(ccs_unseen/1, Text, [], _).
test(legacy_negation_declared) :-
    wam(ccs_neg/1, [], Text0),
    elixir_scope_cuts(ccs_unseen/1, Text0, [legacy_negation(true)], Text),
    assertion(count(Text, "cut_to_guard", 1)).
test(commit_names_its_own_guard) :-
    scoped(ccs_neg/1, [ite_use_y_level(true)], Text),
    split_string(Text, "\n", " ", Lines),
    member(Cut, Lines), string_concat("cut_to_guard ", L, Cut), !,
    string_concat("try_me_else ", L, Try),
    assertion(memberchk(Try, Lines)).

% --- predicates that stay with the interpreter --------------------------

test(haskell_keeps_interpreted, [forall(member(PI, [ccs_first/2, ccs_branch/2, ccs_ifcut/2]))]) :-
    wam(PI, [ite_use_y_level(true)], Text),
    \+ wam_haskell_lowerable(PI, Text, _).
test(haskell_still_lowers, [forall(member(PI, [ccs_plain/1, ccs_ite/2]))]) :-
    wam(PI, [ite_use_y_level(true)], Text),
    once(wam_haskell_lowerable(PI, Text, _)).
test(scala_not_all_clauses_inline) :-
    wam(ccs_first/2, [ite_use_y_level(true)], Text),
    \+ wam_scala_lowerable(user:ccs_first/2, Text, multi_clause_n).
test(scala_keeps_cut_in_condition_interpreted) :-
    wam(ccs_condcut/2, [ite_use_y_level(true)], Text),
    \+ wam_scala_lowerable(user:ccs_condcut/2, Text, _).
test(scala_still_lowers, [forall(member(PI, [ccs_plain/1, ccs_ite/2]))]) :-
    wam(PI, [ite_use_y_level(true)], Text),
    once(wam_scala_lowerable(user:PI, Text, _)).

:- end_tests(wam_clause_cut_scope).

% --- labels with nothing between them, on Elixir -------------------------
% Each label becomes a function of its own; body_of/3 is what it holds.

body_of(Code, Func, Body) :-
    format(string(Head), "  defp ~w(state) do", [Func]),
    sub_string(Code, B, L, _, Head),
    Start is B + L,
    sub_string(Code, Start, _, 0, Rest),
    (   sub_string(Rest, E, _, _, "\n  defp ") -> sub_string(Rest, 0, E, _, Body) ; Body = Rest ),
    !.

lowered(Text, Code) :-
    once(lower_predicate_to_elixir(lab/1, Text, [module_name('M'), ite_use_y_level(true)], Code0)),
    format(string(Code), "~w", [Code0]).

:- begin_tests(wam_elixir_empty_labels).

test(empty_labels_reach_the_continuation) :-
    lowered("lab/1:
    try_me_else L_next
    allocate
    jump L_in
L_in:
L_mid:
L_out:
    deallocate
    proceed
L_next:
    trust_me
    proceed", Code),
    body_of(Code, clause_LIn, In), body_of(Code, clause_LMid, Mid), body_of(Code, clause_LOut, Out),
    assertion(count(In, "clause_LMid(state)", 1)),
    assertion(count(Mid, "clause_LOut(state)", 1)),
    % proceed ends the clause: nothing runs on into the next one.
    assertion(count(Out, "clause_LNext", 0)).
% A label at the very end needs code, however the clause gets to it.
test(jump_to_label_at_the_end, throws(error(wam_elixir_label_without_code(_), _))) :-
    lowered("lab/1:
    jump L_end
L_end:", _).
test(run_into_label_at_the_end, throws(error(wam_elixir_label_without_code(_), _))) :-
    lowered("lab/1:
    get_constant a, A1
L_end:", _).
test(switch_to_label_at_the_end, throws(error(wam_elixir_label_without_code(_), _))) :-
    lowered("lab/1:
    switch_on_constant a:default, b:L_end
    get_constant a, A1
    proceed
L_end:", _).
test(entry_label_without_code, throws(error(wam_elixir_label_without_code(_), _))) :-
    lowered("lab/1:", _).

:- end_tests(wam_elixir_empty_labels).
