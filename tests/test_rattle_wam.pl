:- encoding(utf8).
% Usage: swipl -g run_tests -t halt tests/test_rattle_wam.pl
%
% Stage 5, slices W1 and W2 of the Rattle target: the baseline WAM
% (src/unifyweaver/targets/rattle_wam.pl, docs/proposals/RATTLE_STAGE5_WAM_PLAN.md).
% Checks: the opcode listing per fixture against its golden file and the
% pinned set; the generated .rs through the dialect lint (maraca-pl's syntax
% check included when the submodule is there), the std allowlist and rustc
% (overflow checks on, and -O with them off); answers against SWI; the hooks
% against the WAM on feasible domains; refusals; the exit statuses.
:- set_prolog_flag(encoding, utf8).   % the Rust WAM's sources and templates are UTF-8
% yall first, so its lambdas in the target are expanded at load time (a lambda
% that used an undeclared outer variable would then break here).
:- use_module(library(yall)).
:- use_module('../src/unifyweaver/targets/rattle_target').
:- use_module('../src/unifyweaver/targets/rattle_wam').
:- use_module(library(readutil)).
:- use_module(library(process)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(rattle_check/lint).
:- use_module('../src/unifyweaver/targets/wam_rust_target', [write_wam_rust_project/3]).

:- dynamic wam_failed/0.

pass(T) :- format('[PASS] ~w~n', [T]).
fail_test(T, R) :- format('[FAIL] ~w: ~q~n', [T, R]), ( wam_failed -> true ; assertz(wam_failed) ).

%% ------------------------------------------------------------------
%% Fixtures. The stage 2 predicates (as in test_rattle_target.pl), ones no
%% hook takes, and machine probes. All dynamic: the WAM compiles them as
%% frozen snapshots.
%% ------------------------------------------------------------------

:- dynamic test_sum/3, factorial/2, list_length/2, test_fib/2, is_even/1, is_odd/1,
           w1_append/3, w1_mul_fib/2, w1_member/2,
           w1_digit_name/2, w1_lookup/3, w1_lookup_or/3,
           w1_order/3, w1_order2/3, w1_retry/2, w1_build/1, w1_mk/3, w1_take/2, w1_rebuild/1,
           w1_deep/2, w1_live_y/3, w1_pair/3,
           w1_pick/1, w1_pick2/1, w1_cont/2, w1_alias/4, w1_p/1, w1_user_q/1, w1_data/1, w1_grow/1.

test_sum([], Acc, Acc).
test_sum([H|T], Acc, S) :- Acc1 is Acc + H, test_sum(T, Acc1, S).
factorial(0, 1).
factorial(N, F) :- N > 0, N1 is N - 1, factorial(N1, F1), F is N * F1.
list_length([], 0).
list_length([_|T], N) :- list_length(T, N0), N is N0 + 1.
test_fib(0, 0).
test_fib(1, 1).
test_fib(N, F) :- N > 1, N1 is N - 1, N2 is N - 2, test_fib(N1, F1), test_fib(N2, F2), F is F1 + F2.
is_even(0).
is_even(N) :- N > 0, N1 is N - 1, is_odd(N1).
is_odd(N) :- N > 0, N1 is N - 1, is_even(N1).

% No hook takes these, but for w1_mul_fib/2 since G2.
w1_append([], L, L).
w1_append([H|T], L, [H|R]) :- w1_append(T, L, R).
w1_mul_fib(0, 1).
w1_mul_fib(1, 2).
w1_mul_fib(N, F) :- N > 1, N1 is N - 1, N2 is N - 2, w1_mul_fib(N1, F1), w1_mul_fib(N2, F2), F is F1 * F2.
w1_member(X, [X|_]).
w1_member(X, [_|T]) :- w1_member(X, T).

% Indexing on constants: A1 (switch_on_constant), A2 (switch_on_constant_a2)
% and A2 with a variable clause after the constants (the fallthrough form).
w1_digit_name(1, one).
w1_digit_name(2, two).
w1_digit_name(3, 'three and more').
w1_lookup(_, 0, zero).
w1_lookup(_, 1, one).
w1_lookup_or(_, 0, zero).
w1_lookup_or(_, 1, one).
w1_lookup_or(_, _, many).

% The six comparisons, each clause tried in turn.
w1_order(X, Y, lt) :- X < Y.
w1_order(X, Y, eq) :- X =:= Y.
w1_order(X, Y, gt) :- X > Y.
w1_order2(X, Y, le_ne) :- X =< Y, X =\= Y.
w1_order2(X, Y, ge) :- X >= Y.

% A failed clause after bindings to the output, the heap and a deeper call:
% the retry must see none of them.
w1_retry(N, R) :- R = [N|T], w1_pair(N, T, _), N > 100.
w1_retry(N, R) :- R = got(N, T), T = [N].
w1_pair(N, [N, M], M) :- M is N + 1.

% Nested structures and lists, built in write mode (w1_mk's head, w1_rebuild's
% body) and taken apart in read mode (w1_take's head).
w1_build(X) :- w1_mk(1, 2, S), w1_take(S, X).
w1_mk(A, B, t(f(A), [A, B|g(B)], h(k(B), A))).
w1_take(t(f(X), [_, Y|g(Z)], h(k(W), V)), r(X, Y, Z, W, V)).
w1_rebuild(X) :- w1_take(t(f(1), [3, 4|g(5)], h(k(6), 7)), X).

% Nested calls with live permanent variables across them.
w1_live_y(N, A, B) :- A is N + 1, w1_deep(A, C), B is C * A.
w1_deep(N, M) :- factorial(N, F), M is F + N.

% An inner nondeterministic call whose first answer returns through two
% callers, builds a term with live permanent variables, then fails a later
% guard: the retry must come back through the same callers.
w1_pick(1).
w1_pick(2).
w1_pick(3).
w1_pick2(X) :- w1_pick(Y), X is Y + 100.
w1_cont(T, R) :- w1_pick2(X), Y is X * 10, R = got(T, X, Y, [X|Y]), X >= T.

% Shared and independent unbound variables across outputs.
w1_alias(X, Y, Z, W) :- X = f(A, B, A), Y = A, Z = [B, C], W = g(C, _).

% Module qualification: user: is the same predicate; a colon term used as
% data is not a call.
w1_p(1).
w1_user_q(X) :- user:w1_p(X).
w1_data(X) :- Y = (a:b), Y = (_:Z), X = got(Z).

% Non-tail recursion that never ends: frames grow until fuel stops it.
w1_grow(X) :- w1_grow(Y), X = s(Y).

% Probes for the stops and refusals.
:- dynamic w1_unbound_is/2, w1_atom_is/1, w1_loop/1, w1_cyclic/1, w1_opterm/1, w1_cyclic_unify/0,
           w1_float/1, w1_len/2, w1_undef/1, w1_qualified/1, w1_div/2, w1_calls_builtin/1.
w1_unbound_is(X, Y) :- Y is X + _.
w1_atom_is(Y) :- Y is foo + 1.
w1_div(X, Y) :- Y is X // 2.
w1_loop(X) :- w1_loop(X).
w1_cyclic(X) :- X = f(X).
w1_opterm(X) :- X = 1 + 2.
w1_cyclic_unify :- X = f(X), Y = f(Y), X = Y.
w1_float(X) :- X = 1.5.
w1_len(L, N) :- length(L, N).
w1_undef(X) :- w1_nowhere(X).
w1_qualified(X) :- lists:append([], X, X).
% other_mod:w1_p/1 answers 2, user's w1_p/1 answers 1: a call to the first
% must never be bound to the second, also nested in control constructs.
:- dynamic other_mod:w1_p/1, w1_other_q/1, w1_other_ite/1, w1_other_disj/1, w1_other_neg/1, w1_var_goal/1.
other_mod:w1_p(2).
w1_other_q(X) :- other_mod:w1_p(X).
w1_other_ite(X) :- ( X > 0 -> other_mod:w1_p(X) ; true ).
w1_other_disj(X) :- ( X = 0 ; other_mod:w1_p(X) ).
w1_other_neg(X) :- \+ other_mod:w1_p(X).
w1_var_goal(G) :- call(G).
w1_calls_builtin(X) :- atom_length(X, _).
:- dynamic w2_soft/2, w2_not/1, w2_once/1, w2_all/1.
w2_soft(X, Y) :- ( w1_pick(X) *-> Y = X ; Y = 0 ).
w2_not(X) :- not(w1_pick(X)).
w2_once(X) :- once(w1_pick(X)).
w2_all(L) :- findall(X, w1_pick(X), L).

%% wam_fixture(Pred/Arity, Query, Cases): Query is the wam_query/2 option;
%% each case is a list of argument values (integers or lists of integers).
wam_fixture(test_sum/3, wam_query([1-i64_list, 2-i64], [3]), [[[], 0], [[1, 2, 3], 10], [[-4, 7, 9], -1]]).
wam_fixture(factorial/2, wam_query([1-i64], [2]), [[0], [1], [5], [20], [-3]]).
wam_fixture(list_length/2, wam_query([1-i64_list], [2]), [[[]], [[7]], [[1, 2, 3, 4, 5]]]).
wam_fixture(test_fib/2, wam_query([1-i64], [2]), [[0], [1], [2], [10], [20], [-1]]).
wam_fixture(is_even/1, wam_query([1-i64], []), [[0], [1], [6], [7], [-2]]).
wam_fixture(w1_append/3, wam_query([1-i64_list, 2-i64_list], [3]), [[[], []], [[1, 2], [3]], [[4], []]]).
wam_fixture(w1_mul_fib/2, wam_query([1-i64], [2]), [[0], [1], [2], [6], [9]]).
wam_fixture(w1_member/2, wam_query([2-i64_list], [1]), [[[]], [[3, 1, 2]]]).
wam_fixture(w1_digit_name/2, wam_query([1-i64], [2]), [[1], [2], [3], [4]]).
wam_fixture(w1_lookup/3, wam_query([1-i64, 2-i64], [3]), [[9, 0], [9, 1], [9, 2]]).
wam_fixture(w1_lookup_or/3, wam_query([1-i64, 2-i64], [3]), [[9, 0], [9, 1], [9, 5]]).
wam_fixture(w1_order/3, wam_query([1-i64, 2-i64], [3]), [[1, 2], [2, 2], [3, 2]]).
wam_fixture(w1_order2/3, wam_query([1-i64, 2-i64], [3]), [[1, 2], [2, 2], [3, 2]]).
wam_fixture(w1_retry/2, wam_query([1-i64], [2]), [[5], [101]]).
wam_fixture(w1_build/1, wam_query([], [1]), [[]]).
wam_fixture(w1_rebuild/1, wam_query([], [1]), [[]]).
wam_fixture(w1_live_y/3, wam_query([1-i64], [2, 3]), [[0], [3], [6]]).
wam_fixture(w1_cont/2, wam_query([1-i64], [2]), [[0], [102], [103], [104]]).
wam_fixture(w1_alias/4, wam_query([], [1, 2, 3, 4]), [[]]).
wam_fixture(w1_user_q/1, wam_query([], [1]), [[]]).
wam_fixture(w1_data/1, wam_query([], [1]), [[]]).

%% ------------------------------------------------------------------
%% W2 fixtures: cut, if-then-else, negation, and predicates where one key
%% matches several clauses (try/retry/trust dispatch chains), each with a
%% guard after it where the first answer alone wouldn't show a retry.
%% ------------------------------------------------------------------

:- dynamic w2_max/3, w2_first/1, w2_cut_fail/1, w2_first_of/1, w2_outer/2, w2_count/2, w2_sumto/2,
           w2_kc/2, w2_kc_ge/2,
           w2_sign/2, w2_ite_nd_cond/2, w2_ite_then_nd/2, w2_if_then/2, w2_nested/2, w2_ite_live/2,
           w2_cond_cut/2, w2_then_cut/3, w2_disj/2, w2_disj_cut/2, w2_disj_cut_after/1,
           w2_not_one/1, w2_none_above/1, w2_neg_after_choice/1, w2_dneg/2, w2_neg_cut/1, w2_neg_live/2, w2_neg_clobber/1, w2_ite_clobber/2, w2_busy/1, w2_scale/2,
           w2_color/2, w2_color_ge/2, w2_shape/2, w2_shape_ge/3, w2_tag/3, w2_tag_ge/4, w2_tag_k/1,
           w2_tag_miss/0, w2_snd/3, w2_snd_g/2, w2_snd_f/2, w2_mixed/2, w2_mixed_list/3, w2_mixed_f/2.

% The clause's cut: after builtins only (the clause's choice point is pushed
% before its environment), after a nondeterministic call, before a later
% guard that fails (no retry), in a callee (the caller's choice points stay),
% in a deterministic loop, and in a non-tail recursion.
w2_max(X, Y, X) :- X >= Y, !.
w2_max(_, Y, Y).
w2_first(X) :- w1_pick(X), !.
w2_cut_fail(X) :- w1_pick(X), !, X > 1.
w2_first_of(Y) :- w1_pick(Y), !.
w2_outer(X, Y) :- w1_pick(X), w2_first_of(Y), X >= 2.
w2_count(N, N) :- N >= 300, !.
w2_count(N, R) :- N1 is N + 1, w2_count(N1, R).
w2_sumto(0, 0) :- !.
w2_sumto(N, S) :- N1 is N - 1, w2_sumto(N1, S1), S is S1 + N.

% A cut in a clause entered through a dispatch chain drops the chain's choice
% point too.
w2_kc(b, 0).
w2_kc(a, X) :- X = 1, !.
w2_kc(a, 2).
w2_kc_ge(Min, X) :- w2_kc(a, X), X >= Min.

% If-then-else: chained, a nondeterministic condition (its first answer only),
% a nondeterministic then branch (retried by a later guard), no else, nested,
% values live across the construct, a cut in the condition (local to it), a
% cut in the then branch (the clause's), disjunctions and a cut in one.
w2_sign(X, S) :- ( X > 0 -> S = pos ; X < 0 -> S = neg ; S = zero ).
w2_ite_nd_cond(N, Y) :- ( w1_pick(X), X > N -> Y = X ; Y = none ).
w2_ite_then_nd(Min, Y) :- ( Min > 0 -> w1_pick(Y) ; Y = 0 ), Y >= Min.
w2_if_then(X, Y) :- ( X > 0 -> Y = pos ).
w2_nested(X, Y) :- ( X > 0 -> ( X > 5 -> Y = big ; Y = small ) ; Y = neg ).
w2_ite_live(X, R) :- Y is X * 2, ( Y > 4 -> Z = Y ; Z = 0 ), R = got(Y, Z).
w2_cond_cut(N, Y) :- ( w1_pick(X), !, X > N -> Y = X ; Y = none ).
w2_then_cut(Min, X, Y) :- w1_pick(X), ( X > 1 -> !, Y = big ; Y = small ), X >= Min.
w2_disj(N, X) :- ( X = 1 ; X = 2 ; X = 3 ), X > N.
w2_disj_cut(N, X) :- ( w1_pick(X), X > N, ! ; X = 0 ).
w2_disj_cut_after(X) :- ( X = 5, ! ; X = 6 ), X > 5.

% Negation: plain, over a nondeterministic goal, after a choice point (the
% shared compiler's legacy ((G, !, fail) ; true) form drops that choice point;
% the get_level form keeps it), double (binds nothing), with a cut inside
% (local to it), and with a value live across it.
w2_not_one(X) :- \+ X = 1.
w2_none_above(N) :- \+ ( w1_pick(X), X > N ).
w2_neg_after_choice(X) :- w1_pick(X), \+ X = 1.
w2_dneg(X, Y) :- \+ \+ X = 1, Y = X.
w2_neg_cut(N) :- \+ ( w1_pick(X), !, X > N ).
w2_neg_live(X, R) :- Y is X + 1, \+ Y = 3, R = Y.
% The shared compiler keeps X and N in temporaries across the call to the
% callee here; the generator moves them to permanent registers. w2_scale/2's
% own temporaries (X1, X2, ...) would overwrite them otherwise.
w2_neg_clobber(N) :- \+ ( w2_busy(X), X > N ).
w2_ite_clobber(N, R) :- ( w2_busy(X), X > N -> R = X ; R = none ).
w2_busy(X) :- w1_pick(Y), w2_scale([Y, Y], X).
w2_scale([A, B], X) :- X is A * 5 + B * 5.

% One key, several clauses: constants (switch_on_constant), lists and
% structures inside switch_on_term, structures (switch_on_structure, and its
% A2 form), each reached through a try/retry/trust chain or a clause entry.
w2_color(b, 1).
w2_color(a, 2).
w2_color(c, 3).
w2_color(a, 4).
w2_color(a, 5).
w2_color_ge(Min, N) :- w2_color(a, N), N >= Min.
w2_shape([], 0).
w2_shape([_|_], 1).
w2_shape([_], 2).
w2_shape([], 3).
w2_shape_ge(L, Min, N) :- w2_shape(L, N), N >= Min.
w2_tag(g(X), g, X).
w2_tag(f(X), f1, X).
w2_tag(f(X), f2, Y) :- Y is X * 2.
w2_tag(k(X, Y), k, Z) :- Z is X + Y.
w2_tag_ge(N, Min, T, R) :- w2_tag(f(N), T, R), R >= Min.
w2_tag_k(R) :- w2_tag(k(2, 3), _, R).
w2_tag_miss :- w2_tag(h, _, _).
w2_snd(_, f(X), X).
w2_snd(_, g(X), Y) :- Y is X + 1.
w2_snd_g(N, R) :- w2_snd(0, g(N), R).
w2_snd_f(N, R) :- w2_snd(0, f(N), R).
w2_mixed(a, 1).
w2_mixed(f(_), 2).
w2_mixed([], 3).
w2_mixed(a, 4).
w2_mixed(f(_), 5).
w2_mixed([_], 6).
w2_mixed([_|_], 7).
w2_mixed_list(L, Min, N) :- w2_mixed(L, N), N >= Min.
w2_mixed_f(Min, N) :- w2_mixed(f(1), N), N >= Min.

wam_w2_fixture(w2_max/3, wam_query([1-i64, 2-i64], [3]), [[3, 2], [2, 3], [2, 2]]).
wam_w2_fixture(w2_first/1, wam_query([], [1]), [[]]).
wam_w2_fixture(w2_cut_fail/1, wam_query([], [1]), [[]]).
wam_w2_fixture(w2_outer/2, wam_query([], [1, 2]), [[]]).
wam_w2_fixture(w2_count/2, wam_query([1-i64], [2]), [[0], [299], [500]]).
wam_w2_fixture(w2_sumto/2, wam_query([1-i64], [2]), [[0], [1], [10], [1000]]).
wam_w2_fixture(w2_kc_ge/2, wam_query([1-i64], [2]), [[0], [1], [2]]).
wam_w2_fixture(w2_sign/2, wam_query([1-i64], [2]), [[5], [-5], [0]]).
wam_w2_fixture(w2_ite_nd_cond/2, wam_query([1-i64], [2]), [[0], [1], [2], [3]]).
wam_w2_fixture(w2_ite_then_nd/2, wam_query([1-i64], [2]), [[0], [1], [2], [3], [4], [-1]]).
wam_w2_fixture(w2_if_then/2, wam_query([1-i64], [2]), [[1], [-1]]).
wam_w2_fixture(w2_nested/2, wam_query([1-i64], [2]), [[9], [3], [-2]]).
wam_w2_fixture(w2_ite_live/2, wam_query([1-i64], [2]), [[1], [3]]).
wam_w2_fixture(w2_cond_cut/2, wam_query([1-i64], [2]), [[0], [1], [5]]).
wam_w2_fixture(w2_then_cut/3, wam_query([1-i64], [2, 3]), [[1], [2], [3]]).
wam_w2_fixture(w2_disj/2, wam_query([1-i64], [2]), [[0], [1], [2], [3]]).
wam_w2_fixture(w2_disj_cut/2, wam_query([1-i64], [2]), [[0], [1], [2], [5]]).
wam_w2_fixture(w2_disj_cut_after/1, wam_query([], [1]), [[]]).
wam_w2_fixture(w2_not_one/1, wam_query([1-i64], []), [[1], [2]]).
wam_w2_fixture(w2_none_above/1, wam_query([1-i64], []), [[0], [2], [3]]).
wam_w2_fixture(w2_neg_after_choice/1, wam_query([], [1]), [[]]).
wam_w2_fixture(w2_dneg/2, wam_query([], [1, 2]), [[]]).
wam_w2_fixture(w2_neg_cut/1, wam_query([1-i64], []), [[0], [1]]).
wam_w2_fixture(w2_neg_live/2, wam_query([1-i64], [2]), [[1], [2]]).
wam_w2_fixture(w2_neg_clobber/1, wam_query([1-i64], []), [[5], [15], [25], [30]]).
wam_w2_fixture(w2_ite_clobber/2, wam_query([1-i64], [2]), [[5], [15], [25], [30]]).
wam_w2_fixture(w2_color_ge/2, wam_query([1-i64], [2]), [[0], [3], [5], [6]]).
wam_w2_fixture(w2_shape_ge/3, wam_query([1-i64_list, 2-i64], [3]), [[[], 0], [[], 1], [[7], 0], [[7], 2], [[7], 3], [[1, 2], 1], [[1, 2], 2]]).
wam_w2_fixture(w2_tag_ge/4, wam_query([1-i64, 2-i64], [3, 4]), [[3, 0], [3, 4], [3, 7]]).
wam_w2_fixture(w2_tag_k/1, wam_query([], [1]), [[]]).
wam_w2_fixture(w2_tag_miss/0, wam_query([], []), [[]]).
wam_w2_fixture(w2_snd_g/2, wam_query([1-i64], [2]), [[4]]).
wam_w2_fixture(w2_snd_f/2, wam_query([1-i64], [2]), [[4]]).
wam_w2_fixture(w2_mixed_list/3, wam_query([1-i64_list, 2-i64], [3]), [[[], 0], [[], 4], [[1], 0], [[1], 7], [[1], 8], [[1, 2], 0]]).
wam_w2_fixture(w2_mixed_f/2, wam_query([1-i64], [2]), [[0], [3], [6]]).

%% fixture(Slice, Pred/Arity, Query, Cases): the W1 and W2 fixtures.
fixture(w1, PI, Q, Cases) :- wam_fixture(PI, Q, Cases).
fixture(w2, PI, Q, Cases) :- wam_w2_fixture(PI, Q, Cases).

%% ------------------------------------------------------------------
%% Helpers
%% ------------------------------------------------------------------

wam_code(PI, Opts, Code) :-
    rattle_target:compile_predicate(PI, [rattle_backend(wam), rattle_form(dialect)|Opts], Code).

% Writes and builds a .rs file; Bin is the binary.
build(Code, Flags, Bin) :-
    tmp_file(rattle_wam, Bin),
    atom_concat(Bin, '.rs', File),
    write_rattle_program(Code, File),
    append([['--edition', '2024'], Flags, ['-o', Bin, File]], Argv),
    process_create(path(rustc), Argv, [stdout(null), stderr(pipe(E)), process(P)]),
    read_string(E, _, Err), close(E),
    process_wait(P, S),
    (   S == exit(0) -> true ; format('  rustc: ~s~n', [Err]), fail ).

checked_flags(['-C', 'overflow-checks=on']).
release_flags(['-O', '-C', 'overflow-checks=off']).

% run(+Bin, +Args, -Status, -Stdout, -Stderr)
run(Bin, Args, Status, Out, Err) :-
    process_create(Bin, Args, [stdout(pipe(O)), stderr(pipe(E)), process(P)]),
    read_string(O, _, Out0), close(O),
    read_string(E, _, Err0), close(E),
    process_wait(P, Status),
    split_string(Out0, "", " \n", [Out]),
    split_string(Err0, "", " \n", [Err]).

case_args(Case, Inputs, Args) :-
    findall(A, ( nth1(I, Inputs, _-Kind), nth1(I, Case, V), arg_text(Kind, V, A) ), Args).

arg_text(i64, V, A) :- format(atom(A), "~d", [V]).
arg_text(i64_list, L, A) :- atomic_list_concat(L, ',', A).

% What SWI says: each output printed with print/1 on its own line, true.
% when there is none, false. when the query fails. First answer only.
swi_answer(Name/Arity, wam_query(Inputs, Outputs), Case, Text) :-
    functor(Goal, Name, Arity),
    foldl([P-_, V, G, G]>>arg(P, G, V), Inputs, Case, Goal, _),
    (   catch(once(Goal), _, fail)
    ->  findall(Line, ( member(P, Outputs), arg(P, Goal, O), with_output_to(string(Line), print(O)) ), Lines),
        ( Lines == [] -> Text = "true." ; atomic_list_concat(Lines, '\n', A), atom_string(A, Text) )
    ;   Text = "false."
    ).

% Variable names differ (SWI's _123 against the WAM's _<address>), so each
% answer's variables are renamed _V1, _V2, ... in order of first appearance:
% the same variable keeps one name across output lines, distinct ones differ.
normalise_vars(Text, Norm) :-
    string_codes(Text, Cs),
    phrase(norm_tokens(Ts), Cs),
    foldl(rename_var, Ts, Parts, []-1, _),
    atomic_list_concat(Parts, '', A),
    atom_string(A, Norm).

rename_var(var(Name), Out, Map0-N0, Map-N) :-
    !,
    (   memberchk(Name-K, Map0)
    ->  Map = Map0, N = N0
    ;   K = N0, Map = [Name-K|Map0], N is N0 + 1
    ),
    format(atom(Out), '_V~d', [K]).
rename_var(text(C), Out, S, S) :- atom_codes(Out, [C]).

norm_tokens([var(N)|Ts]) --> "_", var_name(Cs), { Cs \== [], atom_codes(N, Cs) }, !, norm_tokens(Ts).
norm_tokens([text(C)|Ts]) --> [C], !, norm_tokens(Ts).
norm_tokens([]) --> [].
var_name([C|Cs]) --> [C], { code_type(C, alnum) ; C == 0'_ }, !, var_name(Cs).
var_name([]) --> [].

test_alias_normalisation :-
    T = 'W1: the answer check keeps variable identity (shared vs distinct)',
    (   normalise_vars("f(_12,_9,_12)\n_12\n[_9,_44]", A), A == "f(_V1,_V2,_V1)\n_V1\n[_V2,_V3]",
        normalise_vars("f(_G1,_G2,_G1)", B), B == "f(_V1,_V2,_V1)",
        normalise_vars("f(_1,_2,_3)", C), C \== "f(_V1,_V2,_V1)"
    ->  pass(T) ; fail_test(T, mismatch) ).

refuses(Goal, Formal) :-
    catch(( call(Goal), !, fail ), error(F, _), F = Formal).

local_methods(Text, Names) :-
    findall(N, ( sub_string(Text, B, _, _, "fn "),
                 B2 is B + 3, sub_string(Text, B2, 40, _, Tail0),
                 sub_string(Tail0, 0, L, _, N), sub_string(Tail0, L, 1, _, "("),
                 \+ sub_string(N, _, _, _, " ") ),
            Ns0),
    sort(Ns0, Names).

%% ------------------------------------------------------------------
%% The instruction listing (first step of W1)
%% ------------------------------------------------------------------

:- prolog_load_context(directory, D),
   atom_concat(D, '/fixtures/rattle_wam/', F),
   nb_setval(wam_listing_dir, F).

listing_file(Slice, F) :-
    nb_getval(wam_listing_dir, D),
    format(atom(F), '~w~w_opcodes.txt', [D, Slice]).

listing_text(Slice, Text) :-
    findall(PI, fixture(Slice, PI, _, _), Qs),
    findall(P-Ops, ( member(Q, Qs), rattle_wam_listing(Q, L), member(P-Ops, L) ), Pairs0),
    list_to_set(Pairs0, Pairs),
    findall(Line, ( member(N/A-Ops, Pairs), atomic_list_concat(Ops, ' ', OT),
                    format(string(Line), "~w/~w: ~w", [N, A, OT]) ), Lines),
    atomic_list_concat(Lines, '\n', T0),
    format(string(Text), "~w~n", [T0]).

test_listing_golden :-
    test_listing_golden(w1), test_listing_golden(w2).

test_listing_golden(Slice) :-
    upcase_atom(Slice, S),
    format(atom(T), '~w: the opcode listing per fixture matches tests/fixtures/rattle_wam/~w_opcodes.txt', [S, Slice]),
    listing_file(Slice, F),
    listing_text(Slice, Text),
    (   getenv('UW_RATTLE_WAM_REGEN', _)
    ->  (   exists_file(F)
        ->  read_file_to_string(F, Old, []),
            split_string(Old, "\n", "", OLs),
            include([L]>>( sub_string(L, 0, 1, _, "#") ), OLs, Hdr0),
            ( Hdr0 == [] -> Hdr = "" ; atomic_list_concat(Hdr0, '\n', H0), atom_concat(H0, '\n', Hdr) )
        ;   Hdr = ""
        ),
        atom_concat(Hdr, Text, New),
        write_rattle_program(New, F), pass(T)
    ;   read_file_to_string(F, Golden0, []),
        split_string(Golden0, "", "", [Golden]),
        % The file starts with comment lines.
        split_string(Golden, "\n", "", GLs),
        exclude([L]>>( sub_string(L, 0, 1, _, "#") ), GLs, Kept),
        atomic_list_concat(Kept, '\n', GoldenBody),
        (   atom_string(GoldenBody, Text) -> pass(T) ; fail_test(T, listing_differs(Text)) )
    ).

test_listing_is_pinned :-
    T = 'W1: the W1 fixtures emit exactly W1''s pinned opcode set',
    findall(Op, ( wam_fixture(PI, _, _), rattle_wam_listing(PI, L), member(_-Ops, L), member(Op, Ops) ), Ops0),
    sort(Ops0, Used),
    rattle_wam_w1_opcodes(Pinned),
    (   Used == Pinned -> pass(T) ; fail_test(T, used(Used)-pinned(Pinned)) ),
    T2 = 'W2: the W1 and W2 fixtures emit exactly the pinned opcode set',
    findall(Op, ( fixture(_, PI, _, _), rattle_wam_listing(PI, L), member(_-Ops, L), member(Op, Ops) ), Ops2),
    sort(Ops2, Used2),
    rattle_wam_opcodes(Pinned2),
    (   Used2 == Pinned2 -> pass(T2) ; fail_test(T2, used(Used2)-pinned(Pinned2)) ).

%% ------------------------------------------------------------------
%% Generated programs: lint, allowlist, rustc, SWI
%% ------------------------------------------------------------------

test_lint_all :-
    forall(fixture(Slice, PI, Q, _),
           (   upcase_atom(Slice, S),
               format(atom(T), '~w: ~w passes the dialect lint and the std allowlist', [S, PI]),
               (   wam_code(PI, [Q], Code),
                   lint_rattle_source(Code, [form(dialect)], P),
                   allowlist_problems(Code, U0),
                   local_methods(Code, Own),
                   subtract(U0, Own, U)
               ->  ( P == [], U == [] -> pass(T) ; fail_test(T, lint(P)-allowlist(U)) )
               ;   fail_test(T, no_code)
               )
           )).

test_swi_parity :-
    forall(fixture(Slice, PI, Q, Cases),
           (   upcase_atom(Slice, S),
               format(atom(T), '~w: ~w matches SWI on fixed inputs, both builds', [S, PI]),
               wam_code(PI, [Q], Code),
               checked_flags(CF), release_flags(RF),
               (   build(Code, CF, B1), build(Code, RF, B2)
               ->  Q = wam_query(Inputs, _),
                   findall(Case-Want-Got1-Got2,
                           (   member(Case, Cases),
                               case_args(Case, Inputs, Args),
                               swi_answer(PI, Q, Case, Want0), normalise_vars(Want0, Want),
                               run(B1, Args, S1, O1, _), run(B2, Args, S2, O2, _),
                               normalise_vars(O1, Got1), normalise_vars(O2, Got2),
                               \+ ( S1 == exit(0), S2 == exit(0), Got1 == Want, Got2 == Want )
                           ),
                           Bad),
                   ( Bad == [] -> pass(T) ; fail_test(T, Bad) )
               ;   fail_test(T, rustc_failed)
               )
           )).

%% Hooks against the WAM, on declared feasible WAM domains (plan section 5).
hook_case(factorial/2, [input(args)], i64, Ns) :- numlist(0, 20, Ns).
hook_case(test_fib/2, [input(args)], i64, Ns) :- numlist(0, 20, Ns).
hook_case(w1_mul_fib/2, [input(args)], i64, Ns) :- numlist(0, 10, Ns).
hook_case(is_even/1, [input(args)], i64, Ns) :- numlist(-2, 20, Ns).
hook_case(list_length/2, [input(args)], i64_list, [[], [5], [1, 2, 3], [9, 9, 9, 9, 9, 9, 9, 9]]).
hook_case(test_sum/3, [input(args), seed(0)], i64_list, [[], [1], [3, -2, 5], [100, 200, 300, -50]]).

test_hooks_against_wam :-
    forall(hook_case(PI, HookOpts, Kind, Values),
           (   format(atom(T), 'W1: the ~w hook, the WAM and SWI agree on its feasible domain', [PI]),
               (   PI == test_sum/3
               ->  WQ = wam_query([1-i64_list], [3]), Seeded = true
               ;   PI == is_even/1
               ->  WQ = wam_query([1-i64], []), Seeded = false
               ;   WQ = wam_query([1-Kind], [2]), Seeded = false
               ),
               rattle_target:compile_predicate(PI, [rattle_form(dialect)|HookOpts], HookCode),
               ( Seeded == true -> wam_seeded_code(WamCode) ; wam_code(PI, [WQ], WamCode) ),
               checked_flags(CF),
               (   build(HookCode, CF, HB), build(WamCode, CF, WB)
               ->  findall(V-H-W-S,
                           (   member(V, Values), arg_text(Kind, V, A),
                               run(HB, [A], HS, H0, _), run(WB, [A], WS, W0, _),
                               hook_norm(H0, H), hook_norm(W0, W),
                               hook_swi(PI, V, S),
                               \+ ( HS == exit(0), WS == exit(0), H == S, W == S )
                           ),
                           Bad),
                   ( Bad == [] -> pass(T) ; fail_test(T, Bad) )
               ;   fail_test(T, rustc_failed)
               )
           )).

% test_sum/3's hook folds from its seed option; the WAM query passes the seed
% as a constant through a wrapper, so the two read the same one argument.
:- dynamic w1_sum0/2.
w1_sum0(L, S) :- test_sum(L, 0, S).
wam_seeded_code(Code) :- wam_code(w1_sum0/2, [wam_query([1-i64_list], [2])], Code).

hook_norm("true", "true.") :- !.
hook_norm("false", "false.") :- !.
hook_norm(X, X).

hook_swi(test_sum/3, L, S) :- !, ( test_sum(L, 0, R) -> number_string(R, S) ; S = "false." ).
hook_swi(is_even/1, N, S) :- !, ( is_even(N) -> S = "true." ; S = "false." ).
hook_swi(Name/2, V, S) :- G =.. [Name, V, R], ( once(G) -> number_string(R, S) ; S = "false." ).

%% ------------------------------------------------------------------
%% Stops and exit statuses
%% ------------------------------------------------------------------

stop_case('overflow stops with exit 3 (factorial 21)', factorial/2, [wam_query([1-i64], [2])], ['21'], 3).
stop_case('an unbound operand of is/2 stops with exit 4', w1_unbound_is/2, [wam_query([1-i64], [2])], ['1'], 4).
stop_case('an atom operand of is/2 stops with exit 4', w1_atom_is/1, [wam_query([], [1])], [], 4).
stop_case('an evaluable outside + - * stops with exit 4', w1_div/2, [wam_query([1-i64], [2])], ['6'], 4).
stop_case('a loop stops with exit 5 when its fuel runs out', w1_loop/1, [wam_query([], [1]), rattle_wam_fuel(10000)], [], 5).
stop_case('a non-tail recursion that never ends stops with exit 5', w1_grow/1, [wam_query([], [1]), rattle_wam_fuel(20000)], [], 5).
stop_case('unifying two cyclic terms is bounded by fuel (exit 5)', w1_cyclic_unify/0, [wam_query([], []), rattle_wam_fuel(100000)], [], 5).
stop_case('the heap limit stops with exit 5', list_length/2, [wam_query([1-i64_list], [2]), rattle_wam_heap(10)], ['1,2,3,4,5,6,7,8,9'], 5).
stop_case('a cyclic answer is refused at print time (exit 6)', w1_cyclic/1, [wam_query([], [1])], [], 6).
stop_case('an operator term answer is refused at print time (exit 6)', w1_opterm/1, [wam_query([], [1])], [], 6).
stop_case('a bad i64 argument exits 2', factorial/2, [wam_query([1-i64], [2])], ['x'], 2).
stop_case('a bad list argument exits 2', list_length/2, [wam_query([1-i64_list], [2])], ['1,,2'], 2).
stop_case('a missing argument exits 2', factorial/2, [wam_query([1-i64], [2])], [], 2).

test_stops :-
    forall(stop_case(Name, PI, Opts, Args, Code),
           (   format(atom(T), 'W1: ~w, both builds', [Name]),
               wam_code(PI, Opts, Src),
               checked_flags(CF), release_flags(RF),
               (   build(Src, CF, B1), build(Src, RF, B2)
               ->  run(B1, Args, S1, Out1, _), run(B2, Args, S2, Out2, _),
                   (   S1 == exit(Code), S2 == exit(Code), Out1 == "", Out2 == ""
                   ->  pass(T) ; fail_test(T, [S1-Out1, S2-Out2]) )
               ;   fail_test(T, rustc_failed)
               )
           )).

%% ------------------------------------------------------------------
%% Refusals at generation
%% ------------------------------------------------------------------

refusal_case('a float constant is refused', w1_float/1, domain_error(rattle_wam_constant, _)).
refusal_case('a builtin outside the W1 set is refused', w1_calls_builtin/1, domain_error(rattle_wam_builtin, _)).
refusal_case('length/2 is not run', w1_len/2, domain_error(rattle_wam_builtin, length/2)).
refusal_case('a call to an undefined predicate is refused', w1_undef/1, existence_error(rattle_wam_procedure, w1_nowhere/1)).
refusal_case('a module-qualified call is refused (lists:append/3)', w1_qualified/1, domain_error(rattle_wam_call, lists:append/3)).
refusal_case('other_mod:w1_p/1 is refused, not bound to user''s w1_p/1', w1_other_q/1, domain_error(rattle_wam_call, other_mod:w1_p/1)).
refusal_case('other_mod:w1_p/1 in an if-then-else is refused before lowering', w1_other_ite/1, domain_error(rattle_wam_call, other_mod:w1_p/1)).
refusal_case('other_mod:w1_p/1 in a disjunction is refused', w1_other_disj/1, domain_error(rattle_wam_call, other_mod:w1_p/1)).
refusal_case('other_mod:w1_p/1 under negation is refused', w1_other_neg/1, domain_error(rattle_wam_call, other_mod:w1_p/1)).
refusal_case('a variable goal is refused', w1_var_goal/1, domain_error(rattle_wam_builtin, call/1)).
refusal_case('a predicate with no clauses is refused', w1_no_such/3, existence_error(rattle_wam_procedure, w1_no_such/3)).
refusal_case('W2: the soft cut (*->) is refused', w2_soft/2, domain_error(rattle_wam_control, (*->)/2)).
refusal_case('W2: not/1 is not run (a metacall)', w2_not/1, domain_error(rattle_wam_builtin, not/1)).
refusal_case('W2: once/1 is not run', w2_once/1, domain_error(rattle_wam_builtin, once/1)).
refusal_case('W2: findall/3 is not run', w2_all/1, domain_error(rattle_wam_builtin, findall/3)).

test_refusals :-
    forall(refusal_case(Name, PI, Formal),
           (   format(atom(T), 'W1: ~w', [Name]),
               (   refuses(wam_code(PI, [], _), F), F = Formal
               ->  pass(T)
               ;   catch(( wam_code(PI, [], _) -> R = generated ; R = failed ), E, R = E),
                   fail_test(T, R)
               )
           )).

% A W1 builtin redefined in user is refused, not run as the system one. The
% redefinition runs in a child swipl, so this process keeps the system =\=/2.
test_redefined_builtin_refused :-
    T = 'W1: a W1 builtin redefined in user (=\\=/2) is refused at preflight',
    prolog_load_context_dir(Dir),
    atom_concat(Dir, '/../src/unifyweaver/targets/rattle_wam', Mod),
    format(atom(Goal),
           "use_module('~w'), redefine_system_predicate(user:(_ =\\= _)), \
            assertz(user:(_ =\\= _)), assertz(user:(w1_redef(X) :- X =\\= 1)), \
            catch(rattle_wam_program(w1_redef/1, [wam_query([1-i64], [])], _), \
                  error(domain_error(rattle_wam_builtin, redefined((=\\=)/2)), _), halt(0)), \
            halt(1)", [Mod]),
    process_create(path(swipl), ['-q', '-g', Goal, '-t', 'halt(2)'],
                   [stdout(null), stderr(null), process(P)]),
    process_wait(P, S),
    (   S == exit(0) -> pass(T) ; fail_test(T, S) ).

:- prolog_load_context(directory, D), nb_setval(wam_test_dir, D).
prolog_load_context_dir(D) :- nb_getval(wam_test_dir, D).

test_listing_refused :-
    T = 'W1: rattle_wam_listing/2 names the opcodes a refused predicate needs',
    (   rattle_wam_listing(w2_all/1, [w2_all/1-Ops|_]), rattle_wam_opcodes(P), subtract(Ops, P, Extra),
        Extra \== []
    ->  pass(T) ; fail_test(T, no_extra_opcode) ).

%% Synthetic item-level checks of W2's generator passes, on code shapes the
%% fixtures don't reach.
test_w2_synthetic :-
    T1 = 'W2: promotion renames register operands only (a constant and a label spelled like the register stay)',
    Seg1 = [label("t/1"), allocate, get_variable("X1", "A1"), put_variable("X2", "A1"), call("q/1", "1"),
            put_value("X2", "A1"), put_constant("X2", "A2"), builtin_call("=/2", "2"),
            jump("X2"), label("X2"), deallocate, proceed],
    (   rattle_wam:promote_live_temps(t/1-Seg1, t/1-Out1),
        Out1 == [label("t/1"), allocate, get_variable("X1", "A1"), put_variable("Y1", "A1"), call("q/1", "1"),
                 put_value("Y1", "A1"), put_constant("X2", "A2"), builtin_call("=/2", "2"),
                 jump("X2"), label("X2"), deallocate, proceed]
    ->  pass(T1) ; fail_test(T1, mismatch) ),
    T2 = 'W2: a join where only one predecessor crossed a call promotes the register',
    (   join_items(call("q/1", "1"), J1),
        rattle_wam:promote_live_temps(t/1-J1, t/1-O1), memberchk(put_value("Y1", "A1"), O1),
        \+ memberchk(put_value("X3", "A1"), O1),
        join_items(builtin_call("true/0", "0"), J2),
        rattle_wam:promote_live_temps(t/1-J2, t/1-O2), O2 == J2
    ->  pass(T2) ; fail_test(T2, mismatch) ),
    T3 = 'W2: a back edge is refused, not analysed in one pass',
    Back = [label("t/1"), allocate, label("B"), builtin_call("true/0", "0"), jump("B"), deallocate, proceed],
    (   refuses(rattle_wam:promote_live_temps(t/1-Back, _), domain_error(rattle_wam_control, t/1-back_edge("B")))
    ->  pass(T3) ; fail_test(T3, not_refused) ),
    T4 = 'W2: a promoted register used before the environment is refused',
    Early = [label("t/1"), get_variable("X1", "A1"), allocate, call("q/1", "1"), put_value("X1", "A1"),
             deallocate, execute("r/1")],
    (   refuses(rattle_wam:promote_live_temps(t/1-Early, _), domain_error(rattle_wam_register, t/1-live_across_call("X1")))
    ->  pass(T4) ; fail_test(T4, not_refused) ),
    T5 = 'W2: a clause cut with no environment and no call reads the cut register',
    (   rattle_wam:control_items(t/1, [label("t/1"), builtin_call("!/0", "0"), proceed], C5),
        C5 == [label("t/1"), clause_cut(false), proceed]
    ->  pass(T5) ; fail_test(T5, mismatch) ),
    T6 = 'W2: a clause cut after a call with no environment is refused',
    (   refuses(rattle_wam:control_items(t/1, [label("t/1"), call("q/1", "1"), builtin_call("!/0", "0"), proceed], _),
                domain_error(rattle_wam_cut, t/1))
    ->  pass(T6) ; fail_test(T6, not_refused) ),
    T7 = 'W2: get_level outside an environment is refused',
    (   refuses(rattle_wam:control_items(t/1, [label("t/1"), get_level("Y1"), proceed], _),
                domain_error(rattle_wam_cut, t/1-get_level))
    ->  pass(T7) ; fail_test(T7, not_refused) ).

% X3 is written before a clause-body choice; the then branch runs Mid and
% jumps to the join, the else branch runs no call; X3 is read after the join.
join_items(Mid, [label("t/1"), allocate, get_variable("X3", "A1"), try_me_else("E"), Mid, jump("C"),
                 label("E"), trust_me, builtin_call("true/0", "0"), label("C"), put_value("X3", "A1"),
                 deallocate, proceed]).

%% The runtime on hand-written programs: the frameless clause cut, and a cut
%% level above the choice points as a machine error (exit 7).
synthetic_runtime_case('the frameless clause cut drops the clause''s choice point',
    "Instr::TryMeElse(3, 0, false), Instr::Cut(false), Instr::Builtin(Builtin::Fail), Instr::TrustMe, Instr::Proceed",
    exit(0), "false.").
synthetic_runtime_case('without the cut the alternative runs',
    "Instr::TryMeElse(3, 0, false), Instr::Builtin(Builtin::True), Instr::Builtin(Builtin::Fail), Instr::TrustMe, Instr::Proceed",
    exit(0), "true.").
synthetic_runtime_case('a cut level above the choice points is a machine error (exit 7)',
    "Instr::Allocate(1), Instr::PutConstant(Cell::Int(5), Reg::A(0)), Instr::GetVariable(Reg::Y(0), Reg::A(0)), Instr::CutTo(Reg::Y(0)), Instr::Deallocate, Instr::Proceed",
    exit(7), "").

test_w2_synthetic_runtime :-
    rattle_wam:rattle_wam_template_file(TF),
    read_file_to_string(TF, Runtime, []),
    forall(synthetic_runtime_case(Name, Prog, WantS, WantOut),
           (   format(atom(T), 'W2 runtime: ~w', [Name]),
               format(string(Code),
"~s
fn program() -> Vec<Instr> { vec![~s] }
fn main() {
    let prog = program();
    let mut m = Machine::new(2, 1, 100000, 100000, vec![\"[]\", \"+\", \"-\", \"*\"],
        vec![FunctorInfo { name: 1, arity: 2, special: true }, FunctorInfo { name: 2, arity: 2, special: true },
             FunctorInfo { name: 3, arity: 2, special: true }]);
    match m.run(&prog, 0, &[]) {
        Ok(true) => println!(\"true.\"),
        Ok(false) => println!(\"false.\"),
        Err(stop) => { let (code, message) = stop_report(&stop); eprintln!(\"{}\", message); std::process::exit(code); }
    }
}
", [Runtime, Prog]),
               checked_flags(CF),
               (   build(Code, ['-A', 'dead_code', '-A', 'unused'|CF], B), run(B, [], S, Out, _)
               ->  ( S == WantS, Out == WantOut -> pass(T) ; fail_test(T, S-Out) )
               ;   fail_test(T, rustc_failed)
               )
           )).

% Each W2 instruction shows in the generated code where its fixture needs it.
test_w2_instructions :-
    forall(w2_instr_case(PI, Q, Rust),
           (   format(atom(T), 'W2: ~w emits ~w', [PI, Rust]),
               (   wam_code(PI, [Q], Code), sub_string(Code, _, _, _, Rust)
               ->  pass(T) ; fail_test(T, missing(Rust)) )
           )).

w2_instr_case(w2_neg_clobber/1, wam_query([1-i64], []), "Instr::GetVariable(Reg::Y(1), Reg::A(0))").
w2_instr_case(w2_neg_clobber/1, wam_query([1-i64], []), "Instr::UnifyVariable(Reg::X(0))").
w2_instr_case(w2_max/3, wam_query([1-i64, 2-i64], [3]), "Instr::Cut(true)").
w2_instr_case(w2_sign/2, wam_query([1-i64], [2]), "Instr::GetLevel(Reg::Y(").
w2_instr_case(w2_sign/2, wam_query([1-i64], [2]), "Instr::CutTo(Reg::Y(").
w2_instr_case(w2_sign/2, wam_query([1-i64], [2]), "Instr::Jump(").
w2_instr_case(w2_sign/2, wam_query([1-i64], [2]), ", true),").
w2_instr_case(w2_color_ge/2, wam_query([1-i64], [2]), "Instr::Try(").
w2_instr_case(w2_color_ge/2, wam_query([1-i64], [2]), "Instr::Retry(").
w2_instr_case(w2_color_ge/2, wam_query([1-i64], [2]), "Instr::Trust(").
w2_instr_case(w2_tag_k/1, wam_query([], [1]), "Instr::SwitchOnTerm(Reg::A(0), 3, vec![], vec![").
w2_instr_case(w2_snd_g/2, wam_query([1-i64], [2]), "Instr::SwitchOnTerm(Reg::A(1), 3, vec![], vec![").

%% ------------------------------------------------------------------
%% Dispatch (plan section 3.1, 3.2)
%% ------------------------------------------------------------------

test_backend_default :-
    T = 'W1: the default backend is patterns (a refused shape stays refused)',
    (   refuses(rattle_target:compile_predicate(w1_append/3, [rattle_form(dialect)], _),
                domain_error(rattle_supported_predicate, w1_append/3))
    ->  pass(T) ; fail_test(T, not_refused) ).

test_backend_plain_refused :-
    T = 'W1: rattle_backend(wam) refuses the plain form, requested or default',
    (   refuses(rattle_target:compile_predicate(w1_append/3, [rattle_backend(wam)], _), domain_error(rattle_wam_form, plain)),
        refuses(rattle_target:compile_predicate(w1_append/3, [rattle_backend(wam), rattle_form(plain)], _), domain_error(rattle_wam_form, plain))
    ->  pass(T) ; fail_test(T, not_refused) ).

test_backend_auto :-
    T = 'W1: auto keeps the hook where one accepts and falls back to the WAM in .rs only',
    rattle_target:compile_predicate(factorial/2, [rattle_form(dialect)], Hook),
    rattle_target:compile_predicate(factorial/2, [rattle_backend(auto), rattle_form(dialect)], Auto),
    (   Hook == Auto,
        rattle_target:compile_predicate(w1_append/3, [rattle_backend(auto), rattle_form(dialect),
                                                       wam_query([1-i64_list, 2-i64_list], [3])], Wam),
        sub_string(Wam, _, _, _, "baseline WAM"),
        refuses(rattle_target:compile_predicate(w1_append/3, [rattle_backend(auto)], _),
                domain_error(rattle_supported_predicate, w1_append/3)),
        refuses(rattle_target:compile_predicate(w1_no_such/3, [rattle_backend(auto), rattle_form(dialect)], _),
                domain_error(rattle_supported_predicate, w1_no_such/3))
    ->  pass(T) ; fail_test(T, mismatch) ).

test_backend_unknown :-
    T = 'W1: an unknown backend is refused',
    (   refuses(rattle_target:compile_predicate(factorial/2, [rattle_backend(fast)], _), domain_error(rattle_backend, fast))
    ->  pass(T) ; fail_test(T, not_refused) ).

test_query_refused :-
    T = 'W1: a bad wam_query is refused',
    (   refuses(wam_code(factorial/2, [wam_query([3-i64], [2])], _), domain_error(rattle_wam_query_input, _)),
        refuses(wam_code(factorial/2, [wam_query([1-i64], [1])], _), domain_error(rattle_wam_query_output, _)),
        refuses(wam_code(factorial/2, [wam_query([1-float], [2])], _), domain_error(rattle_wam_query_input, _))
    ->  pass(T) ; fail_test(T, not_refused) ).

test_closure :-
    T = 'W1: the call closure is the query, then its callees in call order',
    (   rattle_wam_closure(w1_live_y/3, Ps), Ps == [w1_live_y/3, w1_deep/2, factorial/2],
        rattle_wam_closure(is_even/1, Es), Es == [is_even/1, is_odd/1]
    ->  pass(T) ; fail_test(T, mismatch) ).

test_no_unsafe :-
    T = 'W1: the runtime has no unsafe and prints only from main',
    wam_code(factorial/2, [wam_query([1-i64], [2])], Code),
    (   \+ ( member(U, ["unsafe {", "unsafe fn", "unsafe impl", "unsafe trait"]), sub_string(Code, _, _, _, U) ),
        sub_string(Code, MainAt, _, _, "\nfn main()"),
        forall(( member(M, ["println!", "eprintln!", "print!(", "eprint!("]),
                 sub_string(Code, At, _, _, M) ),
               At > MainAt)
    ->  pass(T) ; fail_test(T, found) ).

%% ------------------------------------------------------------------
%% Cross-check with the Rust WAM's cell machine (plan section 5): one small
%% generated Rust WAM crate, run with the cell path forced (UW_WAM_CELLS) and
%% its stats on, so the run shows it went through the cells; its answers are
%% compared with the Rattle WAM's. Skipped where cargo is missing, failed in CI.
%% ------------------------------------------------------------------

:- dynamic w1x_fact/0, w1x_fib/0, w1x_append/0, w1x_member/0, w1x_mul_fib/0, w1x_retry/0.
w1x_fact :- factorial(10, F), write(F), nl.
w1x_fib :- test_fib(15, F), write(F), nl.
w1x_append :- w1_append([1, 2], [3, 4], L), write(L), nl.
w1x_member :- w1_member(X, [7, 8, 9]), write(X), nl.
w1x_mul_fib :- w1_mul_fib(6, F), write(F), nl.
w1x_retry :- w1_retry(5, R), write(R), nl.

% cross_case(Probe, Pred/Arity, Query, Args)
cross_case(w1x_fact, factorial/2, wam_query([1-i64], [2]), ['10']).
cross_case(w1x_fib, test_fib/2, wam_query([1-i64], [2]), ['15']).
cross_case(w1x_append, w1_append/3, wam_query([1-i64_list, 2-i64_list], [3]), ['1,2', '3,4']).
cross_case(w1x_member, w1_member/2, wam_query([2-i64_list], [1]), ['7,8,9']).
cross_case(w1x_mul_fib, w1_mul_fib/2, wam_query([1-i64], [2]), ['6']).
cross_case(w1x_retry, w1_retry/2, wam_query([1-i64], [2]), ['5']).

cargo_available :-
    catch(( process_create(path(cargo), ['--version'], [stdout(null), stderr(null), process(P)]),
            process_wait(P, exit(0)) ), _, fail).

test_rust_cells_cross_check :-
    T0 = 'W1: the Rust WAM cell machine (UW_WAM_CELLS) gives the Rattle WAM''s answers',
    (   cargo_available
    ->  rust_cross_check(T0)
    ;   getenv('CI', _)
    ->  fail_test(T0, cargo_missing)
    ;   format('[SKIP] ~w: cargo not found~n', [T0])
    ).

rust_cross_check(T0) :-
    findall(user:P/0, cross_case(P, _, _, _), Probes),
    findall(user:PI, ( cross_case(_, Q, _, _), rattle_wam_closure(Q, Ps), member(PI, Ps) ), Preds0),
    append(Probes, Preds0, Preds1), list_to_set(Preds1, Preds),
    tmp_file(w1x_crate, Dir),
    make_directory_path(Dir),
    with_output_to(string(_),
        write_wam_rust_project(Preds, [module_name('w1x'), wam_fallback(true), emit_mode(interpreter)], Dir)),
    cross_driver(Dir),
    format(atom(Cmd), 'cd ~w && cargo build --release --offline --bin w1x_run 2>&1', [Dir]),
    process_create(path(sh), ['-c', Cmd], [stdout(pipe(O)), process(Pid)]),
    read_string(O, _, BuildOut), close(O),
    process_wait(Pid, BS),
    (   BS == exit(0)
    ->  atom_concat(Dir, '/target/release/w1x_run', Bin),
        forall(cross_case(Probe, PI, Q, Args),
               (   format(atom(T), '~w: ~w', [T0, Probe]),
                   format(atom(Key), '~w/0', [Probe]),
                   process_create(Bin, [Key], [stdout(pipe(RO)), stderr(pipe(RE)), process(RP),
                                               environment(['UW_WAM_CELLS'='1', 'UW_WAM_CELLS_STATS'='1'])]),
                   read_string(RO, _, ROut), read_string(RE, _, RErr), close(RO), close(RE),
                   process_wait(RP, _),
                   wam_code(PI, [Q], Code), checked_flags(CF),
                   (   build(Code, CF, B), run(B, Args, exit(0), Out, _)
                   ->  no_spaces(ROut, RN), no_spaces(Out, WN),
                       (   RN == WN, cells_ran(RErr)
                       ->  pass(T)
                       ;   fail_test(T, rust(RN, RErr)-rattle(WN))
                       )
                   ;   fail_test(T, rattle_wam_failed)
                   )
               ))
    ;   fail_test(T0, cargo_build_failed(BuildOut))
    ).

% The cell machine's stats line, with a nonzero step count.
cells_ran(Err) :-
    sub_string(Err, B, _, _, "UW_CELLS_STATS"),
    sub_string(Err, B, _, 0, Rest),
    sub_string(Rest, S, _, _, " steps="),
    S2 is S + 7,
    sub_string(Rest, S2, _, 0, AfterSteps),
    split_string(AfterSteps, " ", "", [N|_]),
    number_string(Steps, N), Steps > 0, !.

no_spaces(S, N) :-
    split_string(S, "", " \n\r", [S1]),
    split_string(S1, " ", "", Parts),
    atomic_list_concat(Parts, '', A), atom_string(A, N).

cross_driver(Dir) :-
    atom_concat(Dir, '/src/bin/w1x_run', BinDir),
    make_directory_path(BinDir),
    atom_concat(BinDir, '/main.rs', Path),
    write_rattle_program(
"use w1x::state::WamState;
use w1x::{setup_foreign_predicates, shared_wam_program};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let key = match args.get(1) {
        Some(k) => k.clone(),
        None => { eprintln!(\"usage: w1x_run <pred/arity>\"); std::process::exit(2); }
    };
    let (code, labels) = shared_wam_program();
    let mut vm = WamState::new(code, labels);
    setup_foreign_predicates(&mut vm);
    let target = match vm.labels.get(&key) {
        Some(pc) => *pc,
        None => { eprintln!(\"NO_LABEL {}\", key); std::process::exit(3); }
    };
    vm.reset_query();
    vm.cp = 0;
    vm.pc = target;
    let ok = vm.run();
    eprintln!(\"run={}\", ok);
}
", Path).

run_tests :-
    retractall(wam_failed),
    test_alias_normalisation,
    test_listing_golden, test_listing_is_pinned, test_listing_refused,
    test_closure, test_lint_all, test_no_unsafe, test_w2_instructions, test_w2_synthetic,
    test_w2_synthetic_runtime,
    test_swi_parity, test_hooks_against_wam, test_stops, test_refusals,
    test_backend_default, test_backend_plain_refused, test_backend_auto, test_backend_unknown,
    test_query_refused, test_redefined_builtin_refused, test_rust_cells_cross_check,
    (   wam_failed -> halt(1) ; true ).
