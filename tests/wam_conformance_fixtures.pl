:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% wam_conformance_fixtures.pl
%
% Shared classic-program fixtures for the cross-target WAM conformance
% harness (test_wam_cross_target_conformance.pl). One source of truth for
% the programs and their expected query results, so every WAM backend is
% checked against the SAME spec rather than re-declaring fixtures per
% target. This is what catches a backend that silently diverges from the
% others (e.g. the Haskell `Proceed` / WAT `allocate` first-arg-indexing
% bugs, where member/2 wrongly succeeded).
%
% DESIGN — coverage vs CI speed. The dominant cost in this harness is
% process startup (scalac/JVM/BEAM/node), not arithmetic. So fixtures
% favour cheap, high-coverage shapes over heavy recursion:
%   - `member` (a set operation) is high-level but far cheaper than a
%     generic recursive algorithm — the preferred everyday case.
%   - `builtins` packs the common arithmetic/comparison/unification
%     builtins into a handful of near-zero-compute queries.
%   - the recursive samples (fib, ack) are kept to SMALL inputs; the
%     harness compiles all predicates into ONE project per target (one
%     compile) and supports CONFORMANCE_SAMPLE for random query
%     subsetting, so a CI run stays fast while coverage accumulates
%     across runs.
%
% A fixture is:
%   conformance_program(Name, Preds)
%     Name   - atom identifying the program
%     Preds  - list of Module:Name/Arity indicators to compile (the
%              program clauses are asserted into `user` at load, below)
%   conformance_query(Name, PredKey, Args, Expected)
%     PredKey  - 'name/arity' atom (the queried predicate)
%     Args     - list of ground PROLOG TERMS (ints, atoms, atom-lists).
%                Kept as terms (not strings) so each adapter can render
%                them to its own driver contract, or synthesise a goal.
%     Expected - `true` or `false` (does the ground query hold?)
%
% Programs are intentionally self-contained (no list-library builtins
% beyond arithmetic) so every target compiles them identically.

:- module(wam_conformance_fixtures,
          [ conformance_program/2,
            conformance_query/4,
            conformance_unsampled/1,
            w3_diagnostic_program/2,
            w3_diagnostic_query/4,
            w3_diagnostic_programs/1
          ]).

% Predicate definitions for W3 join/cut subjects sit between other
% fixture clauses; keep the registries contiguous.
:- discontiguous conformance_program/2.
:- discontiguous conformance_query/4.
:- discontiguous w3_diagnostic_program/2.
:- discontiguous w3_diagnostic_query/4.

% ============================================================
% Program clauses (asserted into user:)
% ============================================================

% --- member/2 — first-argument indexing + list/structure matching ---
:- dynamic user:cmem/2.
user:cmem(X, [X|_]).
user:cmem(X, [_|T]) :- user:cmem(X, T).

% --- append/3 — list construction + recursion + backtracking ---
:- dynamic user:capp/3.
user:capp([], L, L).
user:capp([H|T], L, [H|R]) :- user:capp(T, L, R).

% --- list reverse via accumulator (linear) ---
:- dynamic user:crev_acc/3.
:- dynamic user:clist_reverse/2.
user:crev_acc([], A, A).
user:crev_acc([H|T], A, R) :- user:crev_acc(T, [H|A], R).
user:clist_reverse(L, R) :- user:crev_acc(L, [], R).

% --- Fibonacci (naïve doubly-recursive) — arithmetic + recursion ---
:- dynamic user:cfib/2.
user:cfib(0, 0).
user:cfib(1, 1).
user:cfib(N, R) :- N > 1, N1 is N - 1, N2 is N - 2,
                   user:cfib(N1, R1), user:cfib(N2, R2),
                   R is R1 + R2.

% --- Ackermann — recursion + arithmetic comparison. Kept to SMALL
%     inputs for CI speed (ack(3,3) is correct but ~2400 calls; we use
%     ack(2,_) ≈ a few dozen calls instead). ---
:- dynamic user:cack/3.
user:cack(0, N, R) :- R is N + 1.
user:cack(M, 0, R) :- M > 0, M1 is M - 1, user:cack(M1, 1, R).
user:cack(M, N, R) :- M > 0, N > 0,
                      M1 is M - 1, N1 is N - 1,
                      user:cack(M, N1, R1),
                      user:cack(M1, R1, R).

% --- builtins — packs the common arithmetic / comparison / unification
%     builtins into near-zero-compute queries. Broad coverage, cheap. ---
:- dynamic user:cbi_arith/1.
:- dynamic user:cbi_cmp/1.
:- dynamic user:cbi_eq/1.
% +, -, *, integer div, mod folded into one result: 5+6+12+3+2 = 28.
user:cbi_arith(R) :- A is 2 + 3, B is 10 - 4, C is 3 * 4,
                     D is 17 // 5, E is 17 mod 5,
                     R is A + B + C + D + E.
% the comparison family: >, <, >=, =<, =:=, =\= (1-arity so it succeeds
% only for N=5; kept off 0-arity, which trips a Scala-target codegen
% hang on comparison-only bodies).
user:cbi_cmp(N) :- N > 0, N < 10, N >= 1, N =< 9, N =:= 5, N =\= 4.
% term unification =/2.
user:cbi_eq(X) :- X = foo.

% --- wide/10 — argument registers ABOVE A8 ---
%     Most WAM runtimes special-case a small window of argument
%     registers. A predicate of arity > 8 puts arguments outside that
%     window, and the first clause here fails on argument 9, so the
%     second clause is reached ONLY if A9 and A10 survive backtracking.
%     WAM-Go silently lost them: snapshotAllRegs saved Regs[0..7] and
%     skipped Regs[8..199] as "the X-register range", but A(N) maps to
%     Regs[N-1] and X starts at Regs[100]. Every classic program in this
%     file has arity <= 3, so nothing caught it.
:- dynamic user:cwide/10.
user:cwide(_,_,_,_,_,_,_,_, no, no).
user:cwide(A,B,C,D,E,F,G,H,I,S) :- S is A+B+C+D+E+F+G+H+I.

% --- nested structures inside a cons-cell head ---
%     `[tk(X)|R]` in a head argument makes the runtime destructure a
%     list AND a structure nested inside it, in that order. That is the
%     shape every tokenizer/parser uses, and it exercises two hazards
%     the flat classics never reach:
%       1. the nested get_structure must not clobber the enclosing list
%          context — the cons TAIL still has to be unified afterwards;
%       2. get_structure must dereference before choosing read vs write
%          mode, or an already-bound argument gets a fresh structure
%          built over the top of it.
%     ctail/3 pins the tail specifically; ckind/2 adds multi-clause
%     discrimination on the *inner* functor.
:- dynamic user:cnest/2.
:- dynamic user:ctail/3.
:- dynamic user:ckind/2.
user:cnest([tk(X)|_], X).
user:cnest([_|T], X) :- user:cnest(T, X).
user:ctail([tk(X)|R], X, R).
user:ckind([cnum(V)|_], n(V)).
user:ckind([csym(V)|_], s(V)).
user:ckind([cwd(V)|_],  w(V)).
% Same shape in WRITE mode. Every query in this harness is ground, so a
% head is normally matched, never built — which hides construction bugs
% completely. cbuild_chk/1 calls cbuild_one/2 with its second argument
% UNBOUND, so the runtime has to *build* `[tk(X)|[]]`, and then checks
% the result. WAM-C reserved the cons cells but allocated the nested
% tk/1 structure on top of them, so the tail slot was never written and
% every such query silently failed.
:- dynamic user:cbuild_one/2.
:- dynamic user:cbuild_chk/1.
% NOTE the `==/2`. This check used `=/2` originally, which made it blind
% to the very bug it was written for: if the head never binds the
% caller's L at all, `L = [tk(X)]` simply binds it on the spot and
% reports success. Only an identity comparison proves the head did the
% construction. WAM-Scala passed this query for months while
% `finalizeBuild` skipped the bind-through for A registers, so a clause
% head that builds an output argument never reached its caller — which
% turned `select_uw(H, [X|T], [X|T2])` into a non-terminating generator.
% Same trap `crepeat/1` documents below; same fix.
%
% These two live in their OWN program (`buildnest`), not in `nested`.
% They are the only write-mode queries in the suite, and a backend can
% match nested heads perfectly while failing to build them — Elixir and
% R do exactly that today. Sharing a program would let one xfail blanket
% the read-mode queries too, which is the mistake `repeatvar` was split
% out to avoid.
user:cbuild_one(X, [tk(X)|[]]).
user:cbuild_chk(X) :- user:cbuild_one(X, L), L == [tk(X)].
% A head with a REPEATED variable inside a structure. Matching
% `csame(p(X,X), X)` against a term whose slots are both unbound has to
% bind the second slot, not merely accept it. WAM-Rust's unify_value
% short-circuited on an unbound heap argument and returned success
% without binding, so the caller's term never became p(a,a) — the query
% failed while every individual step "succeeded".
%
% crepeat/1 has to use ==/2 rather than =/2: with the bug, T was left as
% p(_, a), and `T = p(a,a)` would happily bind the remaining slot and
% succeed. Only an identity comparison shows that the binding never
% happened. That does mean crepeat/1 depends on the backend's ==/2
% dereferencing correctly — which is why it lives in its own program.
:- dynamic user:csame/2.
:- dynamic user:crepeat/1.
user:csame(p(X, X), X).
user:crepeat(X) :- T = p(_, _), user:csame(T, X), T == p(X, X).

% --- empty-list identity ---
%     `[]` reached as a cons tail must unify with a literal `[]`. These
%     can be different objects inside a runtime (an interned atom, a
%     package-level constant, an empty list value), and if equality is
%     identity-based they silently differ. WAM-Go ended up with two
%     distinct `[]` atoms because the codegen registered its interned
%     atoms from a Go `init()`, which runs after package-level variable
%     initialisers had already cached a different one.
:- dynamic user:cnil_tail/2.
:- dynamic user:cone/2.
user:cnil_tail([_|T], T).
user:cone(X, [X|[]]).

% --- shared variable first written inside a nested structure ---
%
% Args-first body emission classifies a variable while walking the
% term, then defers the nested put_structure. For
%
%     share_mk(Z) :- share_id(p(f(W), W), Z).
%
% that used to emit set_value for the outer W before the set_variable
% that allocates it, so a valid query failed. share_deep/1 is the same
% shape two functors down (p(f(g(W)), W)). share_sib/1 reuses W in two
% sibling nests (p(f(W), g(W))). share_hd/1 is p(f(W), W) in a head,
% both as a write-mode build (share_hd_ok) and as a ground read
% (share_hd_read).
%
% Sharing is X == Y after peeling the functors. A structural
% `Z == p(f(V), V)` does not work: V is a different variable from the
% one inside Z, and ==/2 does not rename. The ground `no` queries force
% the shared cell to `a` and then require it to be `b`, which is false
% when the two positions are the same variable.
:- dynamic user:share_id/2.
:- dynamic user:share_mk/1.
:- dynamic user:share_mk_ok/1.
:- dynamic user:share_deep/1.
:- dynamic user:share_deep_ok/1.
:- dynamic user:share_sib/1.
:- dynamic user:share_sib_ok/1.
:- dynamic user:share_hd/1.
:- dynamic user:share_hd_ok/1.
:- dynamic user:share_hd_read/1.
user:share_id(X, X).
user:share_mk(Z) :- user:share_id(p(f(W), W), Z).
user:share_mk_ok(ok) :-
    user:share_mk(Z), Z = p(f(X), Y), X == Y.
user:share_mk_ok(no) :-
    user:share_mk(Z), Z = p(f(X), Y), X = a, Y == b.
user:share_deep(Z) :- user:share_id(p(f(g(W)), W), Z).
user:share_deep_ok(ok) :-
    user:share_deep(Z), Z = p(f(g(X)), Y), X == Y.
user:share_deep_ok(no) :-
    user:share_deep(Z), Z = p(f(g(X)), Y), X = a, Y == b.
user:share_sib(Z) :- user:share_id(p(f(W), g(W)), Z).
user:share_sib_ok(ok) :-
    user:share_sib(Z), Z = p(f(X), g(Y)), X == Y.
user:share_sib_ok(no) :-
    user:share_sib(Z), Z = p(f(X), g(Y)), X = a, Y == b.
user:share_hd(p(f(W), W)).
user:share_hd_ok(ok) :-
    user:share_hd(Z), Z = p(f(X), Y), X == Y.
user:share_hd_ok(no) :-
    user:share_hd(Z), Z = p(f(X), Y), X = a, Y == b.
user:share_hd_read(yes) :- user:share_hd(p(f(a), a)).
user:share_hd_read(no) :- user:share_hd(p(f(a), b)).

% --- branch_mk: the same nested write, inside one arm of a fork ---
%
% These are the clauses used for the path-aware repair. dot's branch_mk/1
% source was not in the PR comments, so this is the shape named in the
% review plus the variants that expose a write in the other arm.
%
% branch_mk/1 — if-then-else, nested structure in the THEN arm (the
% reviewer's sketch). branch_pick/1 has both arms, so each query can
% reach either one. W is first set inside p(f(W), W) on the then arm
% and read as q(W) on the else arm.
%
%     branch_pick(then).
%     branch_pick(else).
%     branch_id(X, X).
%     branch_mk(Z) :-
%         branch_pick(Arm),
%         ( Arm = then
%         -> branch_id(p(f(W), W), Z)
%         ;  branch_id(q(W), Z) ).
%
% branch_or/1 — disjunction with the nested structure on the RIGHT, so
% the left arm's set_variable is emitted first. A whole-clause repair
% treats that write as initializing the right arm.
%
%     branch_or(Z) :-
%         ( branch_id(q(W), Z)
%         ; branch_id(p(f(W), W), Z) ).
%
% branch_both/2 — both arms have the nested first-seen pattern.
%
%     branch_both(Flag, Z) :-
%         ( Flag = yes
%         -> branch_id(p(f(W), W), Z)
%         ;  branch_id(p(g(W), W), Z) ).
%
% branch_join/3 — both arms write W, and the continuation reads it.
%
%     branch_join(Flag, Z, A) :-
%         ( Flag = yes
%         -> branch_id(p(f(W), W), Z)
%         ;  branch_id(q(W), Z) ),
%         branch_id(A, W).
:- dynamic user:branch_id/2.
:- dynamic user:branch_pick/1.
:- dynamic user:branch_mk/1.
:- dynamic user:branch_mk_ok/1.
:- dynamic user:branch_or/1.
:- dynamic user:branch_or_ok/1.
:- dynamic user:branch_both/2.
:- dynamic user:branch_both_ok/1.
:- dynamic user:branch_join/3.
:- dynamic user:branch_join_ok/1.
user:branch_id(X, X).
user:branch_pick(then).
user:branch_pick(else).
user:branch_mk(Z) :-
    user:branch_pick(Arm),
    ( Arm = then
    -> user:branch_id(p(f(W), W), Z)
    ;  user:branch_id(q(W), Z)
    ).
user:branch_mk_ok(then_ok) :-
    user:branch_mk(Z), Z = p(f(X), Y), X == Y.
user:branch_mk_ok(then_no) :-
    user:branch_mk(Z), Z = p(f(a), b).
user:branch_mk_ok(else_ok) :-
    user:branch_mk(Z), Z = q(a).
user:branch_or(Z) :-
    ( user:branch_id(q(W), Z)
    ; user:branch_id(p(f(W), W), Z)
    ).
user:branch_or_ok(left) :-
    user:branch_or(Z), Z = q(a).
user:branch_or_ok(right_ok) :-
    user:branch_or(Z), Z = p(f(X), Y), X == Y.
user:branch_or_ok(right_no) :-
    user:branch_or(Z), Z = p(f(a), b).
user:branch_both(Flag, Z) :-
    ( Flag = yes
    -> user:branch_id(p(f(W), W), Z)
    ;  user:branch_id(p(g(W), W), Z)
    ).
user:branch_both_ok(then_ok) :-
    user:branch_both(yes, Z), Z = p(f(X), Y), X == Y.
user:branch_both_ok(then_no) :-
    user:branch_both(yes, Z), Z = p(f(a), b).
user:branch_both_ok(else_ok) :-
    user:branch_both(no, Z), Z = p(g(X), Y), X == Y.
user:branch_both_ok(else_no) :-
    user:branch_both(no, Z), Z = p(g(a), b).
user:branch_join(Flag, Z, A) :-
    ( Flag = yes
    -> user:branch_id(p(f(W), W), Z)
    ;  user:branch_id(q(W), Z)
    ),
    user:branch_id(A, W).
user:branch_join_ok(then_ok) :-
    user:branch_join(yes, Z, A), Z = p(f(X), Y), X == Y, A == X.
user:branch_join_ok(then_no) :-
    user:branch_join(yes, Z, _A), Z = p(f(a), b).
user:branch_join_ok(else_ok) :-
    user:branch_join(no, Z, A), Z = q(a), A == a.
user:branch_join_ok(else_no) :-
    user:branch_join(no, Z, A), Z = q(a), A == b.

% arg_share — arg/3 on a body-built compound must return that
% argument cell. SWI-Prolog answers true: after X = f(Y), arg(1, X, A)
% makes A and Y the same variable, so A == Y holds. A backend that
% drops the specialised `arg` instruction leaves A fresh and the
% comparison fails (or, if the dropped slot shifts a later entry
% onto a choice point, does not terminate).
:- dynamic user:arg_share_ok/1.
user:arg_share_ok(ok) :-
    X = f(Y), arg(1, X, A), A == Y.

% stale_arg — the specialised `arg N, T, D` instruction must not read a
% stale D. When A is a fresh variable the compiler allocates a new X
% register for it; stale_q/1 leaves the atom `a` in that register
% (its head reads f/7's fifth argument into X5). SWI-Prolog answers
% true for stale_ok(fresh). The bound cases check that a D that
% already holds a value is unified with the argument, not overwritten.
:- dynamic user:stale_id/1, user:stale_q/1, user:stale_ok/1.
user:stale_id(_).
user:stale_q(f(_, _, _, _, Y5, _, _)) :- user:stale_id(Y5).
user:stale_ok(fresh) :-
    user:stale_q(f(a, a, a, a, a, a, a)),
    T = f(b), arg(1, T, A), A == b.
user:stale_ok(bound_same) :-
    T = f(b), A = b, arg(1, T, A).
user:stale_ok(bound_other) :-
    T = f(b), A = c, arg(1, T, A).

% switch_multi — a first-argument key shared by several clauses. The
% compiler indexes it with switch_on_constant, whose entry for `red`
% jumps to a try/trust dispatch block. SWI-Prolog answers each query as
% listed with conformance_query/4.
:- dynamic user:sm_color/2, user:sm_ok/1.
user:sm_color(blue, 2).
user:sm_color(red, 1).
user:sm_color(green, 4).
user:sm_color(red, 3).
user:sm_ok(second_red) :- user:sm_color(red, N), N > 1.
user:sm_ok(red_then_bind) :- user:sm_color(red, N), N == 3.
user:sm_ok(red_none) :- user:sm_color(red, 2).
user:sm_ok(green_key) :- user:sm_color(K, 4), K == green.

% redo_frame — the second answer of rb_pick/1, after the caller has
% returned. Each query is true in SWI-Prolog. Reuses branch_id/2.
:- dynamic user:rb_pick/1.
:- dynamic user:rb_a/1.
:- dynamic user:rb_a_ok/1.
:- dynamic user:rb_b/1.
:- dynamic user:rb_b_ok/1.
:- dynamic user:rb_c/1.
:- dynamic user:rb_c_ok/1.
user:rb_pick(then).
user:rb_pick(else).
user:rb_a(Z) :-
    user:rb_pick(A),
    ( A = then -> Z = p ; Z = q ).
user:rb_a_ok(x) :-
    user:rb_a(Z), Z = q.
user:rb_b(Z) :-
    user:rb_pick(A),
    ( A = then -> user:branch_id(p, Z) ; user:branch_id(q, Z) ).
user:rb_b_ok(x) :-
    user:rb_b(Z), Z = q.
user:rb_c(Z) :-
    user:rb_pick(A),
    user:branch_id(A, Z).
user:rb_c_ok(x) :-
    user:rb_c(Z), Z = else.

% --- findall/3 must keep variable identity inside one copied template ---
%
% SWI-Prolog answers true for
%
%     findall(V-V, eqx_pass(V, _), [A-B]), A == B.
%
% eqx_pass/2 succeeds once and does not bind its arguments, so the
% template variable stays free. The two occurrences of V are one
% variable; the copy must be one fresh variable in both sides of the
% pair, and A == B follows.
%
% The list pattern is unified in the next goal. That is the same query:
% the shared compiler only emits the result unification when the third
% argument of findall/3 is a variable.
:- dynamic user:eqx_pass/2.
:- dynamic user:findall_share_ok/1.
user:eqx_pass(_, _).
user:findall_share_ok(ok) :-
    findall(V-V, user:eqx_pass(V, _), L),
    L = [A-B],
    A == B.
% review_link aliases two distinct cells. findall must copy that alias
% group as one fresh variable.
:- dynamic user:review_link/2.
:- dynamic user:findall_share_alias/1.
user:review_link(A, B) :- A = B.
user:findall_share_alias(ok) :-
    findall(X-Y, user:review_link(X, Y), L),
    L = [P-Q],
    P == Q.
% review_two yields two answers. The fresh variable from the first
% answer must not be the fresh variable from the second. This is
% findall_fresh, separate from the within-answer checks above.
% review_link/2 is compiled with it because both clauses call it.
:- dynamic user:review_two/2.
:- dynamic user:findall_share_distinct/1.
user:review_two(A, B) :- user:review_link(A, B).
user:review_two(A, B) :- user:review_link(A, B).
user:findall_share_distinct(ok) :-
    findall(X-Y, user:review_two(X, Y), L),
    L = [P-Q, R-S],
    P == Q,
    R == S,
    P \== R.

% findall_functor: variables in stored findall answers must stay apart
% from variables functor/3 creates later. Rust named both "_F<n>" (from
% different counters), so binding a functor/3 argument could bind a
% saved findall variable of the same name. between/3 makes 3000
% answers without creating variables of its own, so the findall names
% run well past the functor/3 counter and the old scheme always clashed.
:- dynamic user:ffv_all_var/1.
:- dynamic user:findall_functor_apart/1.
user:ffv_all_var([]).
user:ffv_all_var([V|Vs]) :- var(V), user:ffv_all_var(Vs).
user:findall_functor_apart(ok) :-
    findall(V, between(1, 3000, _), L),
    % Count first: an empty or short list would pass the var/1 check.
    length(L, 3000),
    functor(T, f, 8),
    T = f(b, b, b, b, b, b, b, b),
    user:ffv_all_var(L).

% --- NaN identity under ==/2 ---
% SWI-Prolog with the flags init.pl leaves in place (iso=false,
% float_undefined=error) accepts `X is nan` and answers true for
% `X == X`. ==/2 is standard-order identity: compareStandard with eq
% compares float words by equalIndirect, so a NaN matches its own bits.
:- dynamic user:cnan_ident/1.
user:cnan_ident(ok) :- X is nan, X == X.

% ============================================================
% Fixture registry
% ============================================================

conformance_program(member,   [user:cmem/2]).
conformance_program(append,   [user:capp/3]).
conformance_program(reverse,  [user:crev_acc/3, user:clist_reverse/2]).
conformance_program(fib,      [user:cfib/2]).
conformance_program(ack,      [user:cack/3]).
conformance_program(builtins, [user:cbi_arith/1, user:cbi_cmp/1, user:cbi_eq/1]).
conformance_program(wide,      [user:cwide/10]).
conformance_program(nested,    [user:cnest/2, user:ctail/3, user:ckind/2]).
conformance_program(buildnest, [user:cbuild_one/2, user:cbuild_chk/1]).
conformance_program(repeatvar, [user:csame/2, user:crepeat/1]).
conformance_program(emptylist, [user:cnil_tail/2, user:cone/2]).
% share_eq is only the four ==/2 identity checks (the *_ok `ok` queries).
% sharevar is the ground `no` queries and the head-read queries. C++
% ==/2 now respects alias groups, and share_eq and branch_eq have no
% expected failure on any backend.
conformance_program(share_eq, [
    user:share_id/2,
    user:share_mk/1, user:share_mk_ok/1,
    user:share_deep/1, user:share_deep_ok/1,
    user:share_sib/1, user:share_sib_ok/1,
    user:share_hd/1, user:share_hd_ok/1
]).
conformance_program(sharevar, [
    user:share_id/2,
    user:share_mk/1, user:share_mk_ok/1,
    user:share_deep/1, user:share_deep_ok/1,
    user:share_sib/1, user:share_sib_ok/1,
    user:share_hd/1, user:share_hd_ok/1, user:share_hd_read/1
]).
% branch_eq is the unbound ==/2 checks (two fresh variables must be the
% same cell). branch_mk is everything else: ground clashes, the flat
% q(W) arm, and A == a after that cell is bound to an atom. C++ ==/2
% now respects alias groups, and share_eq and branch_eq have no
% expected failure on any backend.
conformance_program(branch_eq, [
    user:branch_id/2, user:branch_pick/1,
    user:branch_mk/1, user:branch_mk_ok/1,
    user:branch_or/1, user:branch_or_ok/1,
    user:branch_both/2, user:branch_both_ok/1,
    user:branch_join/3, user:branch_join_ok/1
]).
conformance_program(branch_mk, [
    user:branch_id/2, user:branch_pick/1,
    user:branch_mk/1, user:branch_mk_ok/1,
    user:branch_or/1, user:branch_or_ok/1,
    user:branch_both/2, user:branch_both_ok/1,
    user:branch_join/3, user:branch_join_ok/1
]).
% arg_share — the query above. One program so a backend that fails
% it can be xfailed on its own.
conformance_program(arg_share, [
    user:arg_share_ok/1
]).
% switch_multi — several clauses behind one switch_on_constant key.
conformance_program(switch_multi, [
    user:sm_color/2, user:sm_ok/1
]).
% stale_arg — arg/3 into a fresh register after a call left a value
% there, and arg/3 into an already-bound A.
conformance_program(stale_arg, [
    user:stale_id/1, user:stale_q/1, user:stale_ok/1
]).
% redo_frame — second answers after the caller returns. Reuses
% branch_id/2. Each query is true in SWI-Prolog.
conformance_program(redo_frame, [
    user:branch_id/2, user:rb_pick/1,
    user:rb_a/1, user:rb_a_ok/1,
    user:rb_b/1, user:rb_b_ok/1,
    user:rb_c/1, user:rb_c_ok/1
]).
conformance_program(findall_share, [
    user:eqx_pass/2,
    user:findall_share_ok/1,
    user:review_link/2,
    user:findall_share_alias/1
]).
conformance_program(findall_fresh, [
    user:review_link/2,
    user:review_two/2,
    user:findall_share_distinct/1
]).
conformance_program(findall_functor, [
    user:ffv_all_var/1,
    user:findall_functor_apart/1
]).
conformance_program(nan_ident, [user:cnan_ident/1]).

% member/2 — the regression that motivated the harness; the preferred
% cheap everyday case (set operation, first-arg indexing, backtracking).
conformance_query(member, 'cmem/2', [a, [a,b,c]], true).
conformance_query(member, 'cmem/2', [b, [a,b,c]], true).
conformance_query(member, 'cmem/2', [c, [a,b,c]], true).
conformance_query(member, 'cmem/2', [z, [a,b,c]], false).
conformance_query(member, 'cmem/2', [a, []],      false).

% append/3
conformance_query(append, 'capp/3', [[a,b], [c],   [a,b,c]], true).
conformance_query(append, 'capp/3', [[],    [a],   [a]],     true).
conformance_query(append, 'capp/3', [[a],   [b],   [a,b]],   true).
conformance_query(append, 'capp/3', [[a],   [b],   [b,a]],   false).

% reverse/2
conformance_query(reverse, 'clist_reverse/2', [[a,b,c], [c,b,a]], true).
conformance_query(reverse, 'clist_reverse/2', [[],      []],      true).
conformance_query(reverse, 'clist_reverse/2', [[a],     [a]],     true).
conformance_query(reverse, 'clist_reverse/2', [[a,b,c], [a,b,c]], false).

% fib/2 — one small recursive sample (fib(10)=55, ~177 calls).
conformance_query(fib, 'cfib/2', [0,  0],  true).
conformance_query(fib, 'cfib/2', [10, 55], true).
conformance_query(fib, 'cfib/2', [10, 54], false).

% ack/3 — small inputs only (ack(2,n)=2n+3).
conformance_query(ack, 'cack/3', [0, 5, 6], true).
conformance_query(ack, 'cack/3', [2, 3, 9], true).
conformance_query(ack, 'cack/3', [2, 3, 8], false).

% builtins — arithmetic, comparison, unification (all near-zero compute).
conformance_query(builtins, 'cbi_arith/1', [28],  true).
conformance_query(builtins, 'cbi_arith/1', [27],  false).
conformance_query(builtins, 'cbi_cmp/1',   [5],   true).
conformance_query(builtins, 'cbi_cmp/1',   [4],   false).
conformance_query(builtins, 'cbi_eq/1',    [foo], true).
conformance_query(builtins, 'cbi_eq/1',    [bar], false).

% wide/10 — arguments above A8 must survive a failed first clause.
% Clause 1 fails on argument 9, so a runtime that drops A9/A10 at the
% choicepoint reports false here.
conformance_query(wide, 'cwide/10', [1,2,3,4,5,6,7,8,9,45], true).
conformance_query(wide, 'cwide/10', [1,2,3,4,5,6,7,8,9,44], false).
% ...and clause 1 itself must still match when it should.
conformance_query(wide, 'cwide/10', [0,0,0,0,0,0,0,0,no,no], true).

% nested — structure inside a cons head, and the cons tail after it.
conformance_query(nested, 'cnest/2', [[tk(a),tk(b)], a], true).
conformance_query(nested, 'cnest/2', [[tk(a),tk(b)], b], true).
conformance_query(nested, 'cnest/2', [[tk(a)],       z], false).
% ctail pins the tail: it is unified AFTER the nested get_structure.
conformance_query(nested, 'ctail/3', [[tk(a),tk(b)], a, [tk(b)]], true).
conformance_query(nested, 'ctail/3', [[tk(a)],       a, []],      true).
conformance_query(nested, 'ctail/3', [[tk(a),tk(b)], a, []],      false).
% ckind discriminates on the inner functor across clauses.
conformance_query(nested, 'ckind/2', [[cnum(7)], n(7)], true).
conformance_query(nested, 'ckind/2', [[csym(x)], s(x)], true).
conformance_query(nested, 'ckind/2', [[cwd(m)],  w(m)], true).
conformance_query(nested, 'ckind/2', [[csym(x)], n(x)], false).
% buildnest — write mode: build `[tk(X)|[]]` with an unbound output, then
% check it with ==/2. Its own program; see the fixture note above.
conformance_query(buildnest, 'cbuild_chk/1', [a], true).
conformance_query(buildnest, 'cbuild_chk/1', [b], true).

% repeatvar — a repeated variable inside a structure. Kept as its own
% program because detecting the bug needs ==/2 (see crepeat/1 below), so
% a backend can diverge here for a term-comparison reason that has
% nothing to do with the nested-head shapes above; a shared program
% would make one xfail blanket both.
conformance_query(repeatvar, 'csame/2',   [p(a,a), a], true).
conformance_query(repeatvar, 'csame/2',   [p(a,b), a], false).
conformance_query(repeatvar, 'crepeat/1', [a], true).

% emptylist — `[]` as a cons tail must equal a literal `[]`.
conformance_query(emptylist, 'cnil_tail/2', [[a],   []],  true).
conformance_query(emptylist, 'cnil_tail/2', [[a,b], [b]], true).
conformance_query(emptylist, 'cnil_tail/2', [[a],   [b]], false).
conformance_query(emptylist, 'cone/2',      [a, [a]],     true).
conformance_query(emptylist, 'cone/2',      [a, [a,b]],   false).

% share_eq — the four ==/2 identity checks. SWI-Prolog succeeds because
% the two occurrences are one variable. C++ ==/2 now respects alias
% groups, and share_eq and branch_eq have no expected failure on any
% backend.
conformance_query(share_eq, 'share_mk_ok/1',   [ok],  true).
conformance_query(share_eq, 'share_deep_ok/1', [ok],  true).
conformance_query(share_eq, 'share_sib_ok/1',  [ok],  true).
conformance_query(share_eq, 'share_hd_ok/1',   [ok],  true).

% sharevar — the ground negative queries and the head read. `no` is
% false because the shared cell is `a`, not `b` (or the ground head
% does not unify). C++ ==/2 now respects alias groups, and share_eq
% and branch_eq have no expected failure on any backend.
conformance_query(sharevar, 'share_mk_ok/1',   [no],  false).
conformance_query(sharevar, 'share_deep_ok/1', [no],  false).
conformance_query(sharevar, 'share_sib_ok/1',  [no],  false).
conformance_query(sharevar, 'share_hd_ok/1',   [no],  false).
conformance_query(sharevar, 'share_hd_read/1', [yes], true).
conformance_query(sharevar, 'share_hd_read/1', [no],  false).

% branch_eq — unbound ==/2. SWI-Prolog succeeds because the nested
% occurrences are one variable (and, after the join, the same variable
% as A). C++ ==/2 now respects alias groups, and share_eq and
% branch_eq have no expected failure on any backend.
conformance_query(branch_eq, 'branch_mk_ok/1',    [then_ok],  true).
conformance_query(branch_eq, 'branch_or_ok/1',    [right_ok], true).
conformance_query(branch_eq, 'branch_both_ok/1',  [then_ok],  true).
conformance_query(branch_eq, 'branch_both_ok/1',  [else_ok],  true).
conformance_query(branch_eq, 'branch_join_ok/1',  [then_ok],  true).

% branch_mk — the other queries. then_no / right_no / else_no fail
% because the shared positions cannot be both `a` and `b`. else_ok and
% left succeed on the flat q(W) arm. join else_ok binds that cell to
% `a` and then compares it to the atom.
conformance_query(branch_mk, 'branch_mk_ok/1',    [then_no],  false).
conformance_query(branch_mk, 'branch_mk_ok/1',    [else_ok],  true).
conformance_query(branch_mk, 'branch_or_ok/1',    [left],     true).
conformance_query(branch_mk, 'branch_or_ok/1',    [right_no], false).
conformance_query(branch_mk, 'branch_both_ok/1',  [then_no],  false).
conformance_query(branch_mk, 'branch_both_ok/1',  [else_no],  false).
conformance_query(branch_mk, 'branch_join_ok/1',  [then_no],  false).
conformance_query(branch_mk, 'branch_join_ok/1',  [else_ok],  true).
conformance_query(branch_mk, 'branch_join_ok/1',  [else_no],  false).

% arg_share — SWI-Prolog succeeds. A and Y are one variable.
conformance_query(arg_share, 'arg_share_ok/1', [ok], true).
conformance_query(switch_multi, 'sm_ok/1', [second_red], true).
conformance_query(switch_multi, 'sm_ok/1', [red_then_bind], true).
conformance_query(switch_multi, 'sm_ok/1', [red_none], false).
conformance_query(switch_multi, 'sm_ok/1', [green_key], true).
conformance_query(stale_arg, 'stale_ok/1', [fresh], true).
conformance_query(stale_arg, 'stale_ok/1', [bound_same], true).
conformance_query(stale_arg, 'stale_ok/1', [bound_other], false).

% redo_frame — each query is the second answer of rb_pick/1.
conformance_query(redo_frame, 'rb_a_ok/1', [x], true).
conformance_query(redo_frame, 'rb_b_ok/1', [x], true).
conformance_query(redo_frame, 'rb_c_ok/1', [x], true).

% findall_share — one copied pair, both sides the same fresh variable.
% SWI-Prolog succeeds. See findall_share_ok/1 above.
conformance_query(findall_share, 'findall_share_ok/1', [ok], true).
% Alias group: X = Y leaves two cells, and the copy must keep them one
% variable.
conformance_query(findall_share, 'findall_share_alias/1', [ok], true).
% findall_fresh — two answers must not share one fresh variable.
conformance_query(findall_fresh, 'findall_share_distinct/1', [ok], true).
conformance_query(findall_functor, 'findall_functor_apart/1', [ok], true).

% nan_ident — `X is nan, X == X` is true in SWI-Prolog.
conformance_query(nan_ident, 'cnan_ident/1', [ok], true).

% ============================================================
% branch_var, findall_var, cond_cut, clause_cut, cut_caller, goal_cut: what the
% shared compiler emits for a variable first seen inside a disjunction, an
% if-then-else, a negation (branch_var) or the goal of findall/3 (findall_var)
% and read after it, and what a cut stops: one nested in a condition
% (cond_cut, cond_cut_all), a clause's own (clause_cut, cut_caller) and the one a negation
% or a condition is compiled with (goal_cut). See init_branch_vars/3 and
% visible_cut/1 in wam_target.pl.
%
% Each program has exactly two queries, so the CI sample of two always
% runs both: `all` calls every shape and needs each right answer, `wrong`
% needs one wrong answer and must fail. A shape leaves its output unbound
% and tests it afterwards. To find the shape that fails, query
% bvj_ok/1 or ccu_ok/1 with its name.
%
% They are separate programs because some targets get findall/3 or one kind
% of cut wrong whatever the compiler emits. An expected failure there must
% not hide the other shapes.
% ============================================================
:- dynamic user:bvj_p/1, user:bvj_k/2, user:bvj_else/2, user:bvj_then/2, user:bvj_right/1,
           user:bvj_fail_then/2, user:bvj_neg/1, user:bvj_undone/1, user:bvj_other_arm/1,
           user:bvj_cond_then/2, user:bvj_nested/2, user:bvj_deep/2, user:bvj_call/2,
           user:bvj_alias/2, user:bvj_retry/2, user:bvj_once/1, user:bvj_both/2,
           user:bvj_ok/1.
user:bvj_p(1).
user:bvj_p(2).
user:bvj_k(X, X).
user:bvj_else(X, Y) :- ( X > 1 -> true ; Z = 1 ), Y = f(Z).
user:bvj_then(X, Y) :- ( X > 1 -> Z = X ; true ), Y = f(Z, Z).
user:bvj_right(Y) :- ( fail ; Z = 1 ), Y = f(Z).
user:bvj_fail_then(X, Y) :- ( X > 1 -> fail ; Z = 1 ), Y = f(Z).
% The negation binds Z, and undoes it.
user:bvj_neg(Z1) :- \+ ( user:bvj_p(Z), Z > 5 ), user:bvj_k(Z, 7), Z1 = Z.
% So does an arm that fails.
user:bvj_undone(Z1) :- ( user:bvj_p(Z), Z > 5 ; true ), user:bvj_k(Z, 3), Z1 = Z.
user:bvj_other_arm(Z1) :- ( user:bvj_p(Z), Z > 5 -> true ; user:bvj_k(Z, 4) ), Z1 = Z.
user:bvj_cond_then(X, Y) :- ( ( X = 1 ; user:bvj_p(Z) ) -> user:bvj_k(Z, Y) ; Y = none ).
user:bvj_nested(X, R) :-
    ( X > 1, ( X > 2 -> A = big ; B = mid ), R0 = [A, B] ; R0 = [B] ),
    R = r(B, R0).
user:bvj_deep(X, Y) :-
    ( X > 1 -> ( X > 2 -> ( X > 3 -> Z = 4 ; true ) ; Z = 2 ) ; true ),
    user:bvj_k(Z, Y).
user:bvj_call(X, Y) :- ( X > 1 -> true ; Z = 1 ), user:bvj_k(Z, W), user:bvj_k(W, V), Y = f(Z, V).
user:bvj_alias(X, Y) :- ( X > 1 -> A = Z ; true ), Z = 1, Y = f(Z, A).
% Its first answer leaves Z unbound; the second comes from bvj_p/1.
user:bvj_retry(X, Y) :- user:bvj_p(X), ( X > 1 -> Z = X ; true ), user:bvj_k(Z, Y).
% One goal, with variables live across calls inside it.
user:bvj_once(Y) :- once(( user:bvj_p(X), ( X > 5 -> true ; Z = X ), user:bvj_k(Z, Y) )).
user:bvj_both(X, Y) :- ( X > 1 -> Z = a ; Z = b ), Y = f(Z).

user:bvj_ok(all) :-
    user:bvj_ok(else), user:bvj_ok(then), user:bvj_ok(unbound), user:bvj_ok(right),
    user:bvj_ok(fail_then), user:bvj_ok(neg), user:bvj_ok(undone), user:bvj_ok(other_arm),
    user:bvj_ok(cond_then), user:bvj_ok(nested), user:bvj_ok(deep), user:bvj_ok(call),
    user:bvj_ok(alias), user:bvj_ok(alias_unbound), user:bvj_ok(retry), user:bvj_ok(once),
    user:bvj_ok(both).
user:bvj_ok(wrong) :- user:bvj_else(0, Y), Y = f(2).
user:bvj_ok(else) :- user:bvj_else(0, Y), Y == f(1).
user:bvj_ok(then) :- user:bvj_then(2, Y), Y == f(2, 2).
user:bvj_ok(unbound) :- user:bvj_then(0, Y), Y = f(A, B), A = 5, B == 5.
user:bvj_ok(right) :- user:bvj_right(Y), Y == f(1).
user:bvj_ok(fail_then) :- user:bvj_fail_then(0, Y), Y == f(1).
user:bvj_ok(neg) :- user:bvj_neg(Y), Y == 7.
user:bvj_ok(undone) :- user:bvj_undone(Y), Y == 3.
user:bvj_ok(other_arm) :- user:bvj_other_arm(Y), Y == 4.
user:bvj_ok(cond_then) :- user:bvj_cond_then(1, Y), Y = 9, Y == 9.
user:bvj_ok(nested) :- user:bvj_nested(2, R), R = r(B, L), B == mid, L = [A, C], C == mid, A = 6, A == 6.
user:bvj_ok(deep) :- user:bvj_deep(2, Y), Y == 2, user:bvj_deep(3, Z), Z = 8, user:bvj_deep(4, W), W == 4.
user:bvj_ok(call) :- user:bvj_call(0, Y), Y == f(1, 1).
user:bvj_ok(alias) :- user:bvj_alias(2, Y), Y == f(1, 1).
user:bvj_ok(alias_unbound) :- user:bvj_alias(0, Y), Y = f(_, A), A = 3, Y == f(1, 3).
user:bvj_ok(retry) :- user:bvj_retry(X, Y), Y == 2, X == 2.
user:bvj_ok(once) :- user:bvj_once(Y), Y == 1.
user:bvj_ok(both) :- user:bvj_both(2, Y), Y == f(a), user:bvj_both(0, Z), Z == f(b).

conformance_program(branch_var, [
    user:bvj_p/1, user:bvj_k/2, user:bvj_else/2, user:bvj_then/2, user:bvj_right/1,
    user:bvj_fail_then/2, user:bvj_neg/1, user:bvj_undone/1, user:bvj_other_arm/1,
    user:bvj_cond_then/2, user:bvj_nested/2, user:bvj_deep/2, user:bvj_call/2,
    user:bvj_alias/2, user:bvj_retry/2, user:bvj_once/1, user:bvj_both/2,
    user:bvj_ok/1
]).
conformance_query(branch_var, 'bvj_ok/1', [all], true).
conformance_query(branch_var, 'bvj_ok/1', [wrong], false).

% What the goal of findall/3 binds is undone when it ends.
:- dynamic user:fvr_p/1, user:fvr_k/2, user:fvr_after/1, user:fvr_ok/1.
user:fvr_p(1).
user:fvr_p(2).
user:fvr_k(X, X).
user:fvr_after(Z1) :- findall(X, ( user:fvr_p(X), user:fvr_k(X, Z) ), _), user:fvr_k(Z, 7), Z1 = Z.
user:fvr_ok(all) :- user:fvr_after(Y), Y == 7.
user:fvr_ok(wrong) :- user:fvr_after(Y), Y == 2.

conformance_program(findall_var, [
    user:fvr_p/1, user:fvr_k/2, user:fvr_after/1, user:fvr_ok/1
]).
conformance_query(findall_var, 'fvr_ok/1', [all], true).
conformance_query(findall_var, 'fvr_ok/1', [wrong], false).

:- dynamic user:ccu_p/1, user:ccu_or/2, user:ccu_then/2, user:ccu_fail/1, user:ccu_caller/1,
           user:ccu_neg/1, user:ccu_right/2, user:ccu_ok/1.
user:ccu_p(1).
user:ccu_p(2).
user:ccu_p(3).
user:ccu_or(X, Y) :- ( ( X = 1 ; X = 2, ! ) -> Y = a ; Y = b ).
user:ccu_or(_, c).
user:ccu_then(X, Y) :- ( ( X > 1 -> user:ccu_p(X), ! ; X = 0 ) -> Y = a ; Y = b ).
user:ccu_then(_, c).
% The cut removes `true`, so the condition fails; the next clause stays.
user:ccu_fail(Y) :- ( ( !, fail ; true ) -> Y = then_branch ; Y = else_branch ).
user:ccu_fail(next_clause).
user:ccu_caller(X) :- user:ccu_p(X), user:ccu_or(2, _).
user:ccu_neg(X) :- user:ccu_p(X), \+ ( X = 1 ; X = 2, ! ).
% The first arm has failed and its choice point is gone when the cut runs;
% it must still drop ccu_p/1's, so X > 1 is not tried with the next answer.
% X is an argument: a variable first seen here would put its put_variable
% between get_level and try_me_else (see cond_level_apart/2 in wam_target.pl).
user:ccu_right(X, Y) :- ( ( fail ; user:ccu_p(X), ! ), X > 1 -> Y = a ; Y = b ).

user:ccu_ok(all) :-
    user:ccu_ok(first), user:ccu_ok(next), user:ccu_ok(then), user:ccu_ok(cut_fail),
    user:ccu_ok(cut_fail_next), user:ccu_ok(caller), user:ccu_ok(neg),
    user:ccu_ok(right_arm).
user:ccu_ok(wrong) :- user:ccu_or(2, Y), Y == b.
user:ccu_ok(first) :- once(user:ccu_or(2, Y)), Y == a.
user:ccu_ok(next) :- user:ccu_or(2, Y), Y == c.
user:ccu_ok(then) :- user:ccu_then(2, Y), Y == c.
user:ccu_ok(cut_fail) :- once(user:ccu_fail(Y)), Y == else_branch.
user:ccu_ok(cut_fail_next) :- user:ccu_fail(Y), Y == next_clause.
user:ccu_ok(caller) :- user:ccu_caller(X), X == 3.
user:ccu_ok(neg) :- user:ccu_neg(X), X == 3.
user:ccu_ok(right_arm) :- user:ccu_right(_, Y), Y == b.

conformance_program(cond_cut, [
    user:ccu_p/1, user:ccu_or/2, user:ccu_then/2, user:ccu_fail/1, user:ccu_caller/1,
    user:ccu_neg/1, user:ccu_right/2, user:ccu_ok/1
]).
conformance_query(cond_cut, 'ccu_ok/1', [all], true).
conformance_query(cond_cut, 'ccu_ok/1', [wrong], false).

:- dynamic user:cor_or/2, user:cor_ok/1.
user:cor_or(X, Y) :- ( ( X = 1 ; X = 2, ! ) -> Y = a ; Y = b ).
user:cor_or(_, c).

% Every answer in order, duplicates kept. findall/3 collects into a fresh
% variable: with a bound result the shared compiler checks nothing.
% X comes from a disjunction, not from facts: Haskell runs the clauses of a
% predicate with three or more in parallel under findall/3, and then goes on
% at the wrong place (main does too).
user:cor_ok(all) :-
    findall(X-Y, ( ( X = 1 ; X = 2 ; X = 3 ), user:cor_or(X, Y) ), L), L = [A, B, C, D, E, F],
    A == 1-a, B == 1-c, C == 2-a, D == 2-c, E == 3-b, F == 3-c.
user:cor_ok(wrong) :- findall(Y, user:cor_or(2, Y), L), L = [_].

conformance_program(cond_cut_all, [user:cor_or/2, user:cor_ok/1]).
conformance_query(cond_cut_all, 'cor_ok/1', [all], true).
conformance_query(cond_cut_all, 'cor_ok/1', [wrong], false).

% An if-then-else, a disjunction or a negation as the last goal of an else-arm
% or a right arm ends where the one around it ends: two labels with nothing
% between them. An `else if` is the common case.
:- dynamic user:nen_p/1, user:nen_q/2, user:nen_chain/2, user:nen_or/1, user:nen_neg/2,
           user:nen_once/2, user:nen_call/2, user:nen_deep/2, user:nen_ok/1.
user:nen_p(1).
user:nen_p(2).
user:nen_p(3).
user:nen_q(1, a).
user:nen_q(2, b).
user:nen_q(3, c).
user:nen_chain(X, Y) :- ( X =:= 1 -> Y = a ; X =:= 2 -> Y = b ; Y = c ).
user:nen_or(Y) :- ( X = 1 ; X = 2 ; X = 3 ), user:nen_q(X, Y).
user:nen_neg(X, Y) :- ( X > 1 -> Y = big ; Y = small, \+ X = 5 ).
user:nen_once(X, Y) :- ( X > 5 -> Y = none ; once(user:nen_q(_, Y)) ).
user:nen_call(X, Y) :- ( X > 2 -> Y = c ; ( X > 1 -> user:nen_q(X, Y) ; user:nen_q(_, Y) ) ).
user:nen_deep(X, Y) :-
    ( X > 3 -> Y = 3 ; ( X > 2 -> Y = 2 ; ( X > 1 -> Y = 1 ; ( user:nen_p(Y) ; Y = 0 ) ) ) ).

user:nen_ok(all) :-
    user:nen_chain(1, Y1), Y1 == a, user:nen_chain(2, Y2), Y2 == b, user:nen_chain(3, Y3), Y3 == c,
    user:nen_or(Y4), Y4 == c, user:nen_neg(1, Y5), Y5 == small, user:nen_once(1, Y6), Y6 == a,
    user:nen_call(1, Y7), Y7 == c, user:nen_call(2, Y8), Y8 == b, user:nen_deep(1, Y9), Y9 == 0.
user:nen_ok(wrong) :- user:nen_chain(2, Y), Y \== b.
user:nen_ok(wrong) :- user:nen_chain(3, Y), Y \== c.
user:nen_ok(wrong) :- user:nen_or(Y), Y == d.
user:nen_ok(wrong) :- user:nen_neg(1, Y), Y \== small.
user:nen_ok(wrong) :- user:nen_once(1, Y), Y \== a.
user:nen_ok(wrong) :- user:nen_call(2, Y), Y \== b.
user:nen_ok(wrong) :- user:nen_deep(3, Y), Y \== 2.

conformance_program(nested_end, [
    user:nen_p/1, user:nen_q/2, user:nen_chain/2, user:nen_or/1, user:nen_neg/2,
    user:nen_once/2, user:nen_call/2, user:nen_deep/2, user:nen_ok/1
]).
conformance_query(nested_end, 'nen_ok/1', [all], true).
conformance_query(nested_end, 'nen_ok/1', [wrong], false).

% A cut anywhere in a clause body, a branch included (unlike one in a
% condition), is the clause's: it stops the predicate's later clauses and the
% goals before it, and nothing of the caller's.
:- dynamic user:clc_p/1, user:clc_rule/1, user:clc_branch/1, user:clc_neck/1,
           user:clc_goal/1, user:clc_call/1, user:clc_middle/1, user:clc_else/1,
           user:clc_arm/1, user:clc_fail/1, user:clc_twice/1, user:clc_ok/1.
user:clc_p(1).
user:clc_p(2).
user:clc_rule(X) :- user:clc_p(X), user:clc_p(_).
user:clc_branch(Y) :- ( user:clc_p(_) -> !, Y = a ; Y = b ).
user:clc_branch(c).
user:clc_neck(Y) :- !, Y = a.
user:clc_neck(c).
user:clc_goal(Y) :- user:clc_p(Y), !.
user:clc_goal(c).
% The goal before the cut has an environment and choice points of its own.
user:clc_call(Y) :- user:clc_rule(Y), !.
user:clc_call(c).
user:clc_middle(z).
user:clc_middle(Y) :- user:clc_p(_), !, Y = a.
user:clc_middle(c).
user:clc_else(Y) :- ( user:clc_p(5) -> Y = b ; user:clc_p(_), !, Y = a ).
user:clc_else(c).
user:clc_arm(Y) :- ( user:clc_p(_), !, Y = a ; Y = b ).
user:clc_arm(c).
user:clc_fail(_) :- user:clc_p(_), !, user:clc_p(5).
user:clc_fail(c).
user:clc_twice(Y) :- user:clc_p(_), !, user:clc_p(Y), !.
user:clc_twice(c).

user:clc_ok(all) :-
    user:clc_branch(Y1), Y1 == a, user:clc_neck(Y2), Y2 == a, user:clc_goal(Y3), Y3 == 1,
    user:clc_call(Y4), Y4 == 1, user:clc_middle(Y5), Y5 == a, user:clc_else(Y6), Y6 == a,
    user:clc_arm(Y7), Y7 == a, user:clc_twice(Y8), Y8 == 1.
user:clc_ok(wrong) :- user:clc_branch(Y), Y == c.
user:clc_ok(wrong) :- user:clc_neck(Y), Y == c.
user:clc_ok(wrong) :- user:clc_goal(Y), Y \== 1.
user:clc_ok(wrong) :- user:clc_call(Y), Y \== 1.
user:clc_ok(wrong) :- user:clc_middle(Y), Y == c.
user:clc_ok(wrong) :- user:clc_else(Y), Y \== a.
user:clc_ok(wrong) :- user:clc_arm(Y), Y \== a.
user:clc_ok(wrong) :- user:clc_fail(_).
user:clc_ok(wrong) :- user:clc_twice(Y), Y \== 1.

conformance_program(clause_cut, [
    user:clc_p/1, user:clc_rule/1, user:clc_branch/1, user:clc_neck/1, user:clc_goal/1,
    user:clc_call/1, user:clc_middle/1, user:clc_else/1, user:clc_arm/1, user:clc_fail/1,
    user:clc_twice/1, user:clc_ok/1
]).
conformance_query(clause_cut, 'clc_ok/1', [all], true).
conformance_query(clause_cut, 'clc_ok/1', [wrong], false).

% The same cut leaves the caller alone: its choice points stay, and its own
% cut still finds its own barrier after the callee's. A clause whose test
% fails before the cut still falls through to the next one.
:- dynamic user:clr_p/1, user:clr_first/2, user:clr_goal/1, user:clr_caller/2,
           user:clr_tail/1, user:clr_callee/1, user:clr_ok/1.
user:clr_p(1).
user:clr_p(2).
user:clr_first(X, Y) :- X > 1, !, Y = a.
user:clr_first(_, c).
user:clr_goal(Y) :- user:clr_p(Y), !.
user:clr_goal(c).
user:clr_caller(X, Y) :- user:clr_p(X), user:clr_goal(Y).
user:clr_tail(Y) :- user:clr_p(_), user:clr_goal(Y).
user:clr_callee(Y) :- user:clr_p(Y), user:clr_goal(_), Y > 1, !.
user:clr_callee(c).

user:clr_ok(all) :-
    user:clr_first(2, Y1), Y1 == a, user:clr_first(0, Y2), Y2 == c,
    user:clr_caller(X3, Y3), X3 == 2, Y3 == 1, user:clr_callee(Y4), Y4 == 2,
    user:clr_tail(Y5), Y5 == 1.
user:clr_ok(wrong) :- user:clr_first(2, Y), Y == c.
user:clr_ok(wrong) :- user:clr_caller(_, Y), Y \== 1.
user:clr_ok(wrong) :- user:clr_tail(Y), Y \== 1.
user:clr_ok(wrong) :- user:clr_callee(Y), Y \== 2.

conformance_program(cut_caller, [
    user:clr_p/1, user:clr_first/2, user:clr_goal/1, user:clr_caller/2,
    user:clr_tail/1, user:clr_callee/1, user:clr_ok/1
]).
conformance_query(cut_caller, 'clr_ok/1', [all], true).
conformance_query(cut_caller, 'clr_ok/1', [wrong], false).

% A negation, once/1 and an if-then-else commit to their own choice point
% only. The legacy cut_ite mode compiles \+ G with the clause's cut, so a
% failing negation there also stops the goals before it and the next clause.
:- dynamic user:clg_p/1, user:clg_next/1, user:clg_before/1, user:clg_multi/1,
           user:clg_both/1, user:clg_once/1, user:clg_ite/2, user:clg_cut/2, user:clg_in_neg/1,
           user:clg_in_cond/2, user:clg_ok/1.
user:clg_p(1).
user:clg_p(2).
user:clg_next(a) :- \+ user:clg_p(1).
user:clg_next(b).
user:clg_before(X) :- user:clg_p(X), \+ X = 1.
% The negated goal leaves a choice point of its own.
user:clg_multi(X) :- user:clg_p(X), \+ ( user:clg_p(Y), Y > X ).
user:clg_both(X) :- user:clg_p(X), \+ X = 1, !.
user:clg_both(c).
user:clg_once(X) :- user:clg_p(X), once(user:clg_p(_)).
user:clg_ite(X, Y) :- user:clg_p(X), ( user:clg_p(Z), Z > 1 -> Y = Z ; Y = 0 ).
user:clg_cut(X, Y) :- \+ user:clg_p(X), !, Y = no.
user:clg_cut(_, yes).
% The negated goal or the condition is a disjunction inside a disjunction.
user:clg_in_neg(X) :- ( user:clg_p(X) ; X = 3 ), \+ ( X = 1 ; X = 2 ; X = 5 ).
user:clg_in_cond(X, Y) :- user:clg_p(X), ( ( X = 7 ; ( X = 1 ; X = 8 ) ) -> Y = in ; Y = out ).

user:clg_ok(all) :-
    user:clg_next(Y1), Y1 == b, user:clg_before(Y2), Y2 == 2, user:clg_multi(Y3), Y3 == 2,
    user:clg_both(Y4), Y4 == 2, user:clg_once(Y5), Y5 == 2, user:clg_ite(X6, Y6), X6 == 2, Y6 == 2,
    user:clg_cut(1, Y7), Y7 == yes, user:clg_cut(5, Y8), Y8 == no,
    user:clg_in_neg(Y9), Y9 == 3, user:clg_in_cond(X10, Y10), X10 == 2, Y10 == out.
user:clg_ok(wrong) :- user:clg_next(Y), Y == a.
user:clg_ok(wrong) :- user:clg_before(Y), Y == 1.
user:clg_ok(wrong) :- user:clg_multi(Y), Y == 1.
user:clg_ok(wrong) :- user:clg_both(Y), Y \== 2.
user:clg_ok(wrong) :- user:clg_ite(_, Y), Y \== 2.
user:clg_ok(wrong) :- user:clg_cut(1, Y), Y == no.
user:clg_ok(wrong) :- user:clg_cut(5, Y), Y == yes.
user:clg_ok(wrong) :- user:clg_in_neg(X), X \== 3.
user:clg_ok(wrong) :- user:clg_in_cond(1, Y), Y \== in.

conformance_program(goal_cut, [
    user:clg_p/1, user:clg_next/1, user:clg_before/1, user:clg_multi/1, user:clg_both/1,
    user:clg_once/1, user:clg_ite/2, user:clg_cut/2, user:clg_in_neg/1,
    user:clg_in_cond/2, user:clg_ok/1
]).
conformance_query(goal_cut, 'clg_ok/1', [all], true).
conformance_query(goal_cut, 'clg_ok/1', [wrong], false).

% ============================================================
% arg_live: a variable first seen in arg/3, which has an instruction of its
% own, and read after a later call. It must get the clause's Y register, as in
% any other goal: an X register does not outlive the call (goal_var_reg/5 in
% wam_target.pl). tests/test_wam_target.pl checks the compiled code.
%
% In alias2, bound2 and mid2 a head variable is still in A2 when T is built
% there, as in build_term.
%
% arl_clob/8 writes many registers. Each shape is a query of its own, and
% `wrong` needs one wrong answer.
% ============================================================
:- dynamic user:arl_clob/8, user:arl_use/8, user:arl_k/2, user:arl_one/1, user:arl_two/1,
           user:arl_alias/2, user:arl_bound/2, user:arl_nested/1, user:arl_pair/1,
           user:arl_mid/2, user:arl_retry/2, user:arl_alias2/2, user:arl_bound2/2, user:arl_mid2/2,
           user:arl_ok/1.
user:arl_clob(A, B, C, D, E, F, G, H) :- user:arl_use(H, G, F, E, D, C, B, A), user:arl_use(A, B, C, D, E, F, G, H).
user:arl_use(_, _, _, _, _, _, _, _).
user:arl_k(1, one).
user:arl_k(2, two).
user:arl_one(Y) :- T = f(a, b), arg(1, T, Z), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8), Y = Z.
% Read again after a second call.
user:arl_two(Y) :-
    T = f(a, b), arg(2, T, Z), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8),
    user:arl_clob(Z, Z, 3, 4, 5, 6, 7, 8), Y = g(Z, T).
% The argument is a variable: Z is that same variable, before and after.
user:arl_alias(Y, V) :-
    T = f(V, b), arg(1, T, Z), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8),
    Z == V, V = c, Y = Z.
% The output is bound already: arg/3 compares.
user:arl_bound(Z, Y) :- Z = a, T = f(a, b), arg(1, T, Z), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8), Y = Z.
user:arl_bound(Z, Y) :- Z = b, T = f(a, b), arg(1, T, Z), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8), Y = Z.
user:arl_nested(Y) :-
    T = f(g(a), b), arg(1, T, U), arg(1, U, Z), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8), Y = h(U, Z).
user:arl_pair(Y) :-
    T = f(a, b), arg(1, T, P), arg(2, T, Q), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8), Y = P-Q.
% arg/3 after a call, and another call after it.
user:arl_mid(Y, X) :- T = f(X, b), user:arl_k(X, _), arg(1, T, Z), user:arl_k(Z, W), Y = Z-W.
% The later call has a second answer.
user:arl_retry(X, Y) :- T = f(a, b), arg(1, T, Z), user:arl_k(X, W), Y = Z-W.
user:arl_alias2(V, Y) :-
    T = f(V, b), arg(1, T, Z), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8),
    Z == V, V = c, Y = Z.
user:arl_bound2(Z, Y) :- T = f(a, b), Z = a, arg(1, T, Z), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8), Y = Z.
user:arl_mid2(X, Y) :- T = f(X, b), user:arl_k(X, _), arg(1, T, Z), user:arl_k(Z, W), Y = Z-W.

user:arl_ok(wrong) :- user:arl_one(Y), Y = b.
user:arl_ok(one) :- user:arl_one(Y), Y == a.
user:arl_ok(two) :- user:arl_two(Y), Y == g(b, f(a, b)).
user:arl_ok(alias) :- user:arl_alias(Y, V), Y == c, V == c.
user:arl_ok(bound) :- user:arl_bound(_, Y), Y == a, \+ user:arl_bound(b, _).
user:arl_ok(nested) :- user:arl_nested(Y), Y == h(g(a), a).
user:arl_ok(pair) :- user:arl_pair(Y), Y == a-b.
user:arl_ok(mid) :- user:arl_mid(Y, 2), Y == 2-two.
user:arl_ok(retry1) :- user:arl_retry(X, Y), X == 1, Y == a-one.
user:arl_ok(retry) :-
    findall(X-Y, user:arl_retry(X, Y), L), L = [X1-Y1, X2-Y2],
    X1 == 1, Y1 == a-one, X2 == 2, Y2 == a-two.
user:arl_ok(alias2) :- user:arl_alias2(V, Y), Y == c, V == c.
user:arl_ok(bound2) :- user:arl_bound2(_, Y), Y == a, \+ user:arl_bound2(b, _).
user:arl_ok(mid2) :- user:arl_mid2(2, Y), Y == 2-two.

conformance_program(arg_live, [
    user:arl_clob/8, user:arl_use/8, user:arl_k/2, user:arl_one/1, user:arl_two/1,
    user:arl_alias/2, user:arl_bound/2, user:arl_nested/1, user:arl_pair/1,
    user:arl_mid/2, user:arl_retry/2, user:arl_alias2/2, user:arl_bound2/2, user:arl_mid2/2,
    user:arl_ok/1
]).
conformance_query(arg_live, 'arl_ok/1', [Shape], true) :-
    member(Shape, [one, two, alias, bound, nested, pair, mid, retry1, retry,
                   alias2, bound2, mid2]).
conformance_query(arg_live, 'arl_ok/1', [wrong], false).

% arg_part: arg/3 into a result that is bound in part. It must unify with the
% argument, not compare. The answer lists here and in arg_live are taken apart
% before ==/2: Haskell finds a findall list different from the same written one.
:- dynamic user:arp_open/1, user:arp_alias/2, user:arp_ok/1.
user:arp_open(Y) :- T = f(g(a)), Z = g(X), arg(1, T, Z), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8), Y = X-Z.
user:arp_alias(V, Y) :- T = f(g(V)), Z = g(X), arg(1, T, Z), user:arl_k(V, W), Y = X-W.
user:arp_ok(open) :- user:arp_open(Y), Y == a-g(a).
user:arp_ok(alias) :-
    findall(V-Y, user:arp_alias(V, Y), L), L = [V1-Y1, V2-Y2],
    V1 == 1, Y1 == 1-one, V2 == 2, Y2 == 2-two.
user:arp_ok(wrong) :- user:arp_open(Y), Y = b-_.

conformance_program(arg_part, [
    user:arl_clob/8, user:arl_use/8, user:arl_k/2,
    user:arp_open/1, user:arp_alias/2, user:arp_ok/1
]).
conformance_query(arg_part, 'arp_ok/1', [open], true).
conformance_query(arg_part, 'arp_ok/1', [alias], true).
conformance_query(arg_part, 'arp_ok/1', [wrong], false).

% ============================================================
% arg_unify: arg/3 unifies its result with the argument, whatever either side
% holds already. The variables get their values before or after the call. Each
% shape is a query of its own, as in arg_live. arg_part has the partly bound
% result over a call.
%
% nvar takes the position from a variable, which is the builtin and not the
% instruction with a literal position.
% ============================================================
:- dynamic user:aru_two/1, user:aru_ok/1.
user:aru_two(2).
% The argument got its value after the term was built.
user:aru_ok(late) :- T = f(V, b), V = a, Z = a, arg(1, T, Z), T == f(a, b).
user:aru_ok(late_part) :- T = f(g(V), b), V = a, Z = g(a), arg(1, T, Z), T == f(g(a), b).
% Two free variables become one.
user:aru_ok(free) :- T = f(V, b), Z = W, arg(1, T, Z), var(W), W = a, V == a.
% Both sides have a hole.
user:aru_ok(both) :- T = f(g(a, Y), b), Z = g(X, c), arg(1, T, Z), X == a, Y == c.
user:aru_ok(same) :- T = f(g(Y, Y), b), Z = g(X, c), arg(1, T, Z), X == c, Y == c.
user:aru_ok(list) :- T = f([a|R], b), Z = [X, c], arg(1, T, Z), X == a, R = [Q], Q == c.
user:aru_ok(tail) :- T = [a, b], Z = [X], arg(2, T, Z), X == b.
user:aru_ok(nvar) :- user:aru_two(N), T = f(a, g(b, Y)), Z = g(X, c), arg(N, T, Z), X == b, Y == c.
% A mismatch fails, and leaves nothing behind.
user:aru_ok(undo) :- T = f(g(Y, b), c), ( Z = g(a, d), arg(1, T, Z) -> fail ; true ), var(Y).
user:aru_ok(mismatch) :- T = f(g(a), b), Z = g(b), arg(1, T, Z).
user:aru_ok(mismatch_same) :- T = f(g(Y, Y), b), Z = g(c, d), arg(1, T, Z).

conformance_program(arg_unify, [user:aru_two/1, user:aru_ok/1]).
conformance_query(arg_unify, 'aru_ok/1', [Shape], true) :-
    member(Shape, [late, late_part, free, both, same, list, tail, nvar, undo]).
conformance_query(arg_unify, 'aru_ok/1', [mismatch], false).
conformance_query(arg_unify, 'aru_ok/1', [mismatch_same], false).

% arg_self: the result is the argument's own variable, which must stay free.
:- dynamic user:ars_ok/1.
user:ars_ok(self) :- T = f(V, b), Z = V, arg(1, T, Z), var(V), V = a, Z == a.
user:ars_ok(nvar_self) :- user:aru_two(N), T = f(a, V), Z = V, arg(N, T, Z), var(V), V = b, Z == b.
user:ars_ok(wrong) :- T = f(V, b), Z = V, arg(1, T, Z), V = a, Z == b.

conformance_program(arg_self, [user:aru_two/1, user:ars_ok/1]).
conformance_query(arg_self, 'ars_ok/1', [self], true).
conformance_query(arg_self, 'ars_ok/1', [nvar_self], true).
conformance_query(arg_self, 'ars_ok/1', [wrong], false).

% unify_self: a free variable unified with itself stays free. (F# bound it to
% itself, and then looped.)
:- dynamic user:uns_ok/1.
user:uns_ok(alias) :- X = Y, X = Y, var(X), X = a, Y == a.
user:uns_ok(term) :- T = f(X, b), T = f(X, b), var(X), X = a, T == f(a, b).
user:uns_ok(wrong) :- X = Y, X = Y, X = a, Y == b.

conformance_program(unify_self, [user:uns_ok/1]).
conformance_query(unify_self, 'uns_ok/1', [alias], true).
conformance_query(unify_self, 'uns_ok/1', [term], true).
conformance_query(unify_self, 'uns_ok/1', [wrong], false).

% output_unify: other builtins whose result is bound in part. Only the F# job
% runs it: Python, Haskell, C, Elixir and WAT get some of these wrong.
:- dynamic user:ouu_ok/1.
user:ouu_ok(univ) :- T = f(a, b), L = [F, X, b], T =.. L, F == f, X == a.
user:ouu_ok(append) :- L = [X, b], append([a], [b], L), X == a.
user:ouu_ok(reverse) :- L = [X, a], reverse([a, b], L), X == b.
user:ouu_ok(copy) :- S = f(a, _), C = f(X, b), copy_term(S, C), X == a.
user:ouu_ok(mismatch) :- L = [_, c], append([a], [b], L).

conformance_program(output_unify, [user:ouu_ok/1]).
conformance_query(output_unify, 'ouu_ok/1', [Shape], true) :-
    member(Shape, [univ, append, reverse, copy]).
conformance_query(output_unify, 'ouu_ok/1', [mismatch], false).

% ============================================================
% clause_redo: a goal after a call rejects the answer, so the call must give its
% next one, through a rule, a last call or a builtin as well. A clause that
% fails, a cut, and what the callers hold must survive that. The F# functions
% mode lost the later answers or crashed on most of these. Only the F# job runs
% this program and redo_facts.
:- dynamic user:crd_k/1, user:crd_pair/2, user:crd_mid/1, user:crd_last/1, user:crd_two/2,
           user:crd_mem/1, user:crd_sel/2, user:crd_regs/3, user:crd_cond/3, user:crd_if/2,
           user:crd_empty/2, user:crd_count/1, user:crd_not/1, user:crd_first/1, user:crd_one/1, user:crd_det/2,
           user:crd_or/1, user:crd_ok/1.
user:crd_k(1).
user:crd_k(2).
user:crd_k(3).
user:crd_pair(1, one).
user:crd_pair(2, two).
user:crd_pair(1, uno).
user:crd_mid(X) :- user:crd_k(Y), X is Y * 10.
user:crd_last(X) :- X = Y, user:crd_k(Y).
user:crd_two(X, Y) :- user:crd_mid(X), user:crd_last(Y), X > 10.
user:crd_mem(X) :- member(X, [1, 2, 3]), X > 1.
user:crd_sel(X, R) :- append([a, b], [c], L), select(X, L, R), X \== a.
user:crd_regs(X, Y, R) :- X > Y, R = X.
user:crd_regs(X, Y, R) :- R = X-Y.
user:crd_cond(X, Y, R) :- ( X > Y -> R = gt(X, Y) ; R = le(X, Y) ).
user:crd_if(X, R) :- ( user:crd_pair(X, _) -> R = found ; R = missing ).
user:crd_empty([], none).
user:crd_empty(a, atom).
user:crd_count(0).
user:crd_count(N) :- N > 0, M is N - 1, user:crd_count(M).
user:crd_not(X) :- X > 0, !, fail.
user:crd_not(_).
user:crd_first(X) :- user:crd_k(X), !.
user:crd_first(9).
user:crd_one(1).
user:crd_det(X, Y) :- user:crd_one(X), !, Y = a.
user:crd_det(_, b).
user:crd_or(X) :- ( X = 1, ! ; X = 2 ).
user:crd_or(3).

user:crd_ok(second) :- user:crd_k(X), X == 2.
user:crd_ok(last) :- user:crd_k(X), X == 3.
user:crd_ok(later_clause) :- user:crd_pair(X, two), X == 2.
user:crd_ok(same_key) :- user:crd_pair(1, Y), Y == uno.
user:crd_ok(rule) :- user:crd_mid(X), X == 30.
user:crd_ok(last_call) :- user:crd_last(X), X == 3.
user:crd_ok(two_calls) :- user:crd_two(X, Y), X == 30, Y == 2.
user:crd_ok(member) :- user:crd_mem(X), X == 3.
user:crd_ok(select) :- user:crd_sel(X, R), X == c, R == [a, b].
user:crd_ok(clause_args) :- user:crd_regs(1, 2, R), R == 1-2.
user:crd_ok(cond_args) :- user:crd_cond(1, 2, R), R == le(1, 2).
user:crd_ok(empty_list) :- append([], [], L), user:crd_empty(L, R), R == none.
user:crd_ok(deep) :- user:crd_count(20000).
user:crd_ok(cut_own) :- user:crd_k(X), user:crd_first(Y), X == 2, Y == 1.
user:crd_ok(cut_after_call) :- user:crd_det(1, Y), Y == a.
user:crd_ok(cut_fail) :- user:crd_not(5).
user:crd_ok(cut_answers) :- user:crd_first(X), X > 1.
user:crd_ok(cut_clauses) :- user:crd_det(1, Y), Y == b.
user:crd_ok(cut_branch) :- user:crd_or(X), X > 1.
user:crd_ok(one_match) :- user:crd_if(2, R), R == missing.
user:crd_ok(none) :- user:crd_k(X), user:crd_mid(Y), Y < X.

conformance_program(clause_redo, [
    user:crd_k/1, user:crd_pair/2, user:crd_mid/1, user:crd_last/1, user:crd_two/2,
    user:crd_mem/1, user:crd_sel/2, user:crd_regs/3, user:crd_cond/3, user:crd_if/2,
    user:crd_empty/2, user:crd_count/1, user:crd_not/1, user:crd_first/1, user:crd_one/1, user:crd_det/2,
    user:crd_or/1, user:crd_ok/1
]).
conformance_query(clause_redo, 'crd_ok/1', [Shape], true) :-
    member(Shape, [second, last, later_clause, same_key, rule, last_call, two_calls, member,
                   select, clause_args, cond_args, empty_list, deep, cut_own, cut_after_call]).
conformance_query(clause_redo, 'crd_ok/1', [Shape], false) :-
    member(Shape, [cut_fail, cut_answers, cut_clauses, cut_branch, one_match, none]).

% redo_facts: the same for a table of facts, which F# keeps out of the clause
% code from 64 rows on.
:- dynamic user:rdf_row/2, user:rdf_det/2, user:rdf_ok/1.
:- forall(between(1, 70, N), ( K is N mod 7, assertz(user:rdf_row(K, N)) )).
user:rdf_det(K, Y) :- user:rdf_row(K, _), !, Y = a.
user:rdf_det(_, b).
user:rdf_ok(second) :- user:rdf_row(3, N), N == 10.
user:rdf_ok(free_key) :- user:rdf_row(K, N), N > 60, K == 0.
user:rdf_ok(cut_after_call) :- user:rdf_det(3, Y), Y == a.
user:rdf_ok(cut_clauses) :- user:rdf_det(3, Y), Y == b.

conformance_program(redo_facts, [user:rdf_row/2, user:rdf_det/2, user:rdf_ok/1]).
conformance_query(redo_facts, 'rdf_ok/1', [Shape], true) :-
    member(Shape, [second, free_key, cut_after_call]).
conformance_query(redo_facts, 'rdf_ok/1', [cut_clauses], false).

% ============================================================
% build_term: a term built in an argument register that still holds a head
% variable. That variable must not become the term (F# did bind it, unless the
% term contained it). blt_nested and build_head are the other side: there the
% variable stands for the term, and must be bound to it.
%
% Each shape is a query of its own, as in arg_live. two1 and after1 look at the
% first answer; build_answers checks all of them, with findall/3.
% ============================================================
:- dynamic user:blt_sink/1, user:blt_id/2, user:blt_k/1, user:blt_struct/2, user:blt_list/2,
           user:blt_free/1, user:blt_free_list/1, user:blt_two/2, user:blt_out/2,
           user:blt_nested/2, user:blt_inside/2, user:blt_after/3, user:blt_ok/1.
user:blt_sink(_).
user:blt_id(X, X).
user:blt_k(1).
user:blt_k(2).
user:blt_struct(V, Y) :- T = f(V, b), Y = c, user:blt_sink(T).
user:blt_list(V, Y) :- T = [V, b], Y = c, user:blt_sink(T).
% The argument of a call: X is in A1.
user:blt_free(X) :- user:blt_sink(g(7)), var(X).
user:blt_free_list(X) :- user:blt_sink([7]), var(X).
% Three answers: the variable is free again on backtracking.
user:blt_two(Y, Z) :- user:blt_k(X), T = f(X, b), Y = X, Z = T.
user:blt_two(Y, Z) :- T = [q], Y = 3, Z = T.
% The term contains one head variable, and the other one is in A2.
user:blt_out(X, Y) :- user:blt_id(f(X), T), X = 1, Y = T.
user:blt_nested(V, Y) :- T = f(g(V), [h(V), i]), Y = c-T.
% Y is in A2 and inside the term, and gets its value afterwards.
user:blt_inside(R, Y) :- T = f(Y, b), Y = c, R = T.
% The call after the build has two answers.
user:blt_after(V, Y, R) :- T = f(V, b), user:blt_k(Y), R = T.

user:blt_ok(wrong) :- user:blt_struct(a, Y), Y = f(_, _).
user:blt_ok(struct) :- user:blt_struct(a, Y), Y == c.
user:blt_ok(list) :- user:blt_list(a, Y), Y == c.
user:blt_ok(free) :- user:blt_free(_).
user:blt_ok(free_list) :- user:blt_free_list(_).
user:blt_ok(two1) :- user:blt_two(Y, Z), Y == 1, Z == f(1, b).
user:blt_ok(out) :- user:blt_out(X, Y), X == 1, Y == f(1).
user:blt_ok(nested) :- user:blt_nested(a, Y), Y == c-f(g(a), [h(a), i]).
user:blt_ok(inside) :- user:blt_inside(R, Y), Y == c, R == f(c, b).
user:blt_ok(after1) :- user:blt_after(a, Y, R), Y == 1, R == f(a, b).

conformance_program(build_term, [
    user:blt_sink/1, user:blt_id/2, user:blt_k/1, user:blt_struct/2, user:blt_list/2,
    user:blt_free/1, user:blt_free_list/1, user:blt_two/2, user:blt_out/2,
    user:blt_nested/2, user:blt_inside/2, user:blt_after/3, user:blt_ok/1
]).
conformance_query(build_term, 'blt_ok/1', [Shape], true) :-
    member(Shape, [struct, list, free, free_list, two1, out, nested, inside,
                   after1]).
conformance_query(build_term, 'blt_ok/1', [wrong], false).

% build_answers: all the answers of blt_two and blt_after, in order. The lists
% are taken apart as in arg_live.
:- dynamic user:blt_all/1.
user:blt_all(two) :-
    findall(Y-Z, user:blt_two(Y, Z), L), L = [Y1-Z1, Y2-Z2, Y3-Z3],
    Y1 == 1, Z1 == f(1, b), Y2 == 2, Z2 == f(2, b), Y3 == 3, Z3 == [q].
user:blt_all(after) :-
    findall(Y-R, user:blt_after(a, Y, R), L), L = [Y1-R1, Y2-R2],
    Y1 == 1, R1 == f(a, b), Y2 == 2, R2 == f(a, b).
user:blt_all(wrong) :- findall(Y-Z, user:blt_two(Y, Z), L), L = [_, _].

conformance_program(build_answers, [
    user:blt_k/1, user:blt_two/2, user:blt_after/3, user:blt_all/1
]).
conformance_query(build_answers, 'blt_all/1', [two], true).
conformance_query(build_answers, 'blt_all/1', [after], true).
conformance_query(build_answers, 'blt_all/1', [wrong], false).

% build_head: a clause head builds the caller's variable.
:- dynamic user:blh_struct/2, user:blh_list/2, user:blh_ok/1.
user:blh_struct(f(X, b), X).
user:blh_list([X, b], X).
user:blh_ok(wrong) :- user:blh_struct(Y, a), Y = f(b, _).
user:blh_ok(struct) :- user:blh_struct(Y, a), Y = f(A, B), A == a, B == b.
user:blh_ok(list) :- user:blh_list(Y, a), Y = [A, B], A == a, B == b.

conformance_program(build_head, [user:blh_struct/2, user:blh_list/2, user:blh_ok/1]).
conformance_query(build_head, 'blh_ok/1', [struct], true).
conformance_query(build_head, 'blh_ok/1', [list], true).
conformance_query(build_head, 'blh_ok/1', [wrong], false).

% ============================================================
% findall_live, findall_live_new, findall_live_sum: a variable that is in the
% template of an aggregate but not in its goal, and the result variable. Both
% are read after the goal, so they must be in Y registers when the goal calls
% a predicate. The aggregate is the first goal of each clause here: in a later
% goal every variable gets a Y register anyway. arl_clob/8 writes many
% registers.
%
% Three programs, because some targets have an older gap in one of them: an
% unbound variable inside a compound answer (new), or sum/1 (sum). Only one
% answer holds an unbound variable: whether two answers keep theirs apart is
% findall_fresh's question.
% ============================================================
:- dynamic user:fll_bare/1, user:fll_head/2, user:fll_head_bare/2, user:fll_ok/1,
           user:fll_new/1, user:fll_new_ok/1, user:fll_sum/2, user:fll_sum_ok/1.
user:fll_bare(L) :- findall(_, user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8), L).
user:fll_head(H, L) :- findall(f(X, H), ( user:arl_k(X, _), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8) ), L).
user:fll_head_bare(H, L) :- findall(H, ( user:arl_k(_, _), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8) ), L).
user:fll_ok(all) :- user:fll_ok(bare), user:fll_ok(head), user:fll_ok(head_bare).
user:fll_ok(wrong) :- user:fll_head(h, L), L = [f(_, B)|_], B = k.
user:fll_ok(bare) :- user:fll_bare(L), L = [Z], Z = new, Z == new.
user:fll_ok(head) :- user:fll_head(h, L), L = [f(X1, H1), f(X2, H2)], X1 == 1, H1 == h, X2 == 2, H2 == h.
user:fll_ok(head_bare) :- user:fll_head_bare(h, L), L = [H1, H2], H1 == h, H2 == h.

conformance_program(findall_live, [
    user:arl_clob/8, user:arl_use/8, user:arl_k/2, user:fll_bare/1, user:fll_head/2,
    user:fll_head_bare/2, user:fll_ok/1
]).
conformance_query(findall_live, 'fll_ok/1', [all], true).
conformance_query(findall_live, 'fll_ok/1', [bare], true).
conformance_query(findall_live, 'fll_ok/1', [head], true).
conformance_query(findall_live, 'fll_ok/1', [head_bare], true).
conformance_query(findall_live, 'fll_ok/1', [wrong], false).

user:fll_new(L) :- findall(f(X, _), ( user:arl_k(X, two), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8) ), L).
user:fll_new_ok(all) :- user:fll_new(L), L = [f(X, Z)], X == 2, Z = new, Z == new.
user:fll_new_ok(wrong) :- user:fll_new(L), L = [f(X, _)], X == 1.

conformance_program(findall_live_new, [
    user:arl_clob/8, user:arl_use/8, user:arl_k/2, user:fll_new/1, user:fll_new_ok/1
]).
conformance_query(findall_live_new, 'fll_new_ok/1', [all], true).
conformance_query(findall_live_new, 'fll_new_ok/1', [wrong], false).

user:fll_sum(H, S) :- aggregate_all(sum(H), ( user:arl_k(_, _), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8) ), S).
user:fll_sum_ok(all) :- user:fll_sum(30, S), S =:= 60.
user:fll_sum_ok(wrong) :- user:fll_sum(30, S), S =:= 30.

conformance_program(findall_live_sum, [
    user:arl_clob/8, user:arl_use/8, user:arl_k/2, user:fll_sum/2, user:fll_sum_ok/1
]).
conformance_query(findall_live_sum, 'fll_sum_ok/1', [all], true).
conformance_query(findall_live_sum, 'fll_sum_ok/1', [wrong], false).

% findall_result, sum_result: where the result of an aggregate goes. It is
% unified, after the last answer: with an unbound variable that shares its
% value (alias, share), with a result for no answers at all (empty), with a
% term that is bound already (bound), and with one that does not match
% (mismatch, which must fail). The goal calls a predicate, as above.
:- dynamic user:fre_alias/2, user:fre_share/2, user:fre_empty/1, user:fre_bound/1, user:fre_ok/1,
           user:fsu_alias/2, user:fsu_share/2, user:fsu_empty/1, user:fsu_bound/1, user:fsu_ok/1.
user:fre_alias(L, L) :- findall(X, ( user:arl_k(X, _), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8) ), L).
user:fre_share(L, M) :- L = M, findall(X, ( user:arl_k(X, _), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8) ), L).
user:fre_empty(L) :- findall(X, ( user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8), user:arl_k(X, three) ), L).
user:fre_bound(L) :- findall(X, ( user:arl_k(X, _), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8) ), L).
user:fre_ok(alias) :- user:fre_alias(L, M), L = [X1, X2], X1 == 1, X2 == 2, M = [Y1|_], Y1 == 1.
user:fre_ok(share) :- user:fre_share(L, M), L = [X1, X2], X1 == 1, X2 == 2, M = [Y1|_], Y1 == 1.
user:fre_ok(empty) :- user:fre_empty(L), L == [].
user:fre_ok(bound) :- user:fre_bound([X, 2]), X == 1.
user:fre_ok(mismatch) :- user:fre_bound([1, 3]).

conformance_program(findall_result, [
    user:arl_clob/8, user:arl_use/8, user:arl_k/2, user:fre_alias/2, user:fre_share/2,
    user:fre_empty/1, user:fre_bound/1, user:fre_ok/1
]).
conformance_query(findall_result, 'fre_ok/1', [alias], true).
conformance_query(findall_result, 'fre_ok/1', [share], true).
conformance_query(findall_result, 'fre_ok/1', [empty], true).
conformance_query(findall_result, 'fre_ok/1', [bound], true).
conformance_query(findall_result, 'fre_ok/1', [mismatch], false).

% findall_partly: the result is a term with variables in it, known only in
% part. Those variables get their values from the list of answers: the tail
% (open, rest), elements (last), parts of an element (term, inner), a variable
% that an answer brought with it (fresh), and with aggregate_all's bag and set
% (bag, set). A result that does not match fails, also when a part of it did
% (mismatch, short, long), and the part that was bound is undone (undo).
:- dynamic user:fpa_list/1, user:fpa_terms/1, user:fpa_fresh/1, user:fpa_bag/1, user:fpa_set/1,
           user:fpa_undo/1, user:fpa_ok/1.
user:fpa_list(L) :- findall(X, user:arl_k(X, _), L).
user:fpa_terms(L) :- findall(f(X, Y), user:arl_k(X, Y), L).
user:fpa_fresh(L) :- findall(f(X, _), user:arl_k(X, _), L).
user:fpa_bag(L) :- aggregate_all(bag(X), user:arl_k(X, _), L).
user:fpa_set(L) :- aggregate_all(set(X), user:arl_k(X, _), L).
user:fpa_undo(X) :- user:fpa_list([X, 7]).
user:fpa_undo(X) :- X = kept.
user:fpa_ok(open) :- user:fpa_list([X|T]), X == 1, T = [Y], Y == 2.
user:fpa_ok(rest) :- user:fpa_list([1|T]), T = [Y], Y == 2.
user:fpa_ok(last) :- user:fpa_list([1, Y]), Y == 2.
user:fpa_ok(term) :- user:fpa_terms([f(X, Y)|_]), X == 1, Y == one.
user:fpa_ok(inner) :- user:fpa_terms([f(1, Y), f(X, two)]), X == 2, Y == one.
user:fpa_ok(fresh) :- user:fpa_fresh([f(X, Z)|_]), X == 1, Z = new, Z == new.
user:fpa_ok(bag) :- user:fpa_bag([X|T]), X == 1, T = [Y], Y == 2.
user:fpa_ok(set) :- user:fpa_set([X|T]), X == 1, T = [Y], Y == 2.
user:fpa_ok(undo) :- user:fpa_undo(X), X == kept.
user:fpa_ok(mismatch) :- user:fpa_list([_, 7]).
user:fpa_ok(short) :- user:fpa_list([_]).
user:fpa_ok(long) :- user:fpa_list([_, _, _|_]).

conformance_program(findall_partly, [
    user:arl_k/2, user:fpa_list/1, user:fpa_terms/1, user:fpa_fresh/1, user:fpa_bag/1,
    user:fpa_set/1, user:fpa_undo/1, user:fpa_ok/1
]).
conformance_query(findall_partly, 'fpa_ok/1', [open], true).
conformance_query(findall_partly, 'fpa_ok/1', [rest], true).
conformance_query(findall_partly, 'fpa_ok/1', [last], true).
conformance_query(findall_partly, 'fpa_ok/1', [term], true).
conformance_query(findall_partly, 'fpa_ok/1', [inner], true).
conformance_query(findall_partly, 'fpa_ok/1', [fresh], true).
conformance_query(findall_partly, 'fpa_ok/1', [bag], true).
conformance_query(findall_partly, 'fpa_ok/1', [set], true).
conformance_query(findall_partly, 'fpa_ok/1', [undo], true).
conformance_query(findall_partly, 'fpa_ok/1', [mismatch], false).
conformance_query(findall_partly, 'fpa_ok/1', [short], false).
conformance_query(findall_partly, 'fpa_ok/1', [long], false).

% findall_fixed: the template is a constant, so the list has it once for each
% answer (atom, number, float, nil, conj), not what the goal left in its first
% argument (not_fact); also in a branch and in another aggregate (branch,
% inner). aggregate_all/3 with a constant: bag, set, sum, max, min.
:- dynamic user:ffx_atom/1, user:ffx_num/1, user:ffx_float/1, user:ffx_nil/1, user:ffx_none/1,
           user:ffx_branch/2, user:ffx_inner/1, user:ffx_conj/1, user:ffx_bag/1, user:ffx_set/1,
           user:ffx_sum/1, user:ffx_sum_none/1, user:ffx_max/1, user:ffx_min/1, user:ffx_ok/1.
user:ffx_atom(L) :- findall(x, user:arl_k(_, _), L).
user:ffx_num(L) :- findall(7, user:arl_k(_, _), L).
user:ffx_float(L) :- findall(1.5, user:arl_k(_, _), L).
user:ffx_nil(L) :- findall([], user:arl_k(_, _), L).
user:ffx_none(L) :- findall(x, user:arl_k(_, three), L).
user:ffx_branch(N, L) :- ( N > 1 -> findall(x, user:arl_k(_, _), L) ; findall(y, user:arl_k(N, _), L) ).
user:ffx_inner(L) :- findall(In, ( user:arl_k(_, _), findall(x, user:arl_k(_, two), In) ), L).
user:ffx_conj(L) :- findall(x, ( user:arl_k(X, _), X > 1 ), L).
user:ffx_bag(L) :- aggregate_all(bag(x), user:arl_k(_, _), L).
user:ffx_set(L) :- aggregate_all(set(x), user:arl_k(_, _), L).
user:ffx_sum(S) :- aggregate_all(sum(5), user:arl_k(_, _), S).
user:ffx_sum_none(S) :- aggregate_all(sum(5), user:arl_k(_, three), S).
user:ffx_max(M) :- aggregate_all(max(5), user:arl_k(_, _), M).
user:ffx_min(M) :- aggregate_all(min(-5), user:arl_k(_, _), M).
user:ffx_ok(atom) :- user:ffx_atom(L), L = [A, B], A == x, B == x.
user:ffx_ok(number) :- user:ffx_num(L), L = [A, B], A =:= 7, B =:= 7.
user:ffx_ok(float) :- user:ffx_float(L), L = [A, B], A =:= 1.5, B =:= 1.5.
user:ffx_ok(nil) :- user:ffx_nil(L), L = [A, B], A == [], B == [].
user:ffx_ok(none) :- user:ffx_none(L), L == [].
user:ffx_ok(not_fact) :- user:ffx_atom(L), L = [A|_], A == 1.
user:ffx_ok(branch) :- user:ffx_branch(2, L), L = [A, B], A == x, B == x, user:ffx_branch(1, M), M = [C], C == y.
user:ffx_ok(inner) :- user:ffx_inner(L), L = [A, B], A = [C], C == x, B = [D], D == x.
user:ffx_ok(conj) :- user:ffx_conj(L), L = [A], A == x.
user:ffx_ok(bag) :- user:ffx_bag(L), L = [A, B], A == x, B == x.
user:ffx_ok(set) :- user:ffx_set(L), L = [A], A == x.
user:ffx_ok(sum) :- user:ffx_sum(S), S =:= 10.
user:ffx_ok(sum_none) :- user:ffx_sum_none(S), S =:= 0.
user:ffx_ok(max) :- user:ffx_max(M), M =:= 5.
user:ffx_ok(min) :- user:ffx_min(M), M =:= -5.
conformance_program(findall_fixed, [
    user:arl_k/2, user:ffx_atom/1, user:ffx_num/1, user:ffx_float/1, user:ffx_nil/1, user:ffx_none/1,
    user:ffx_branch/2, user:ffx_inner/1, user:ffx_conj/1, user:ffx_bag/1, user:ffx_set/1,
    user:ffx_sum/1, user:ffx_sum_none/1, user:ffx_max/1, user:ffx_min/1, user:ffx_ok/1
]).
conformance_query(findall_fixed, 'ffx_ok/1', [atom], true).
conformance_query(findall_fixed, 'ffx_ok/1', [number], true).
conformance_query(findall_fixed, 'ffx_ok/1', [float], true).
conformance_query(findall_fixed, 'ffx_ok/1', [nil], true).
conformance_query(findall_fixed, 'ffx_ok/1', [none], true).
conformance_query(findall_fixed, 'ffx_ok/1', [not_fact], false).
conformance_query(findall_fixed, 'ffx_ok/1', [branch], true).
conformance_query(findall_fixed, 'ffx_ok/1', [inner], true).
conformance_query(findall_fixed, 'ffx_ok/1', [conj], true).
conformance_query(findall_fixed, 'ffx_ok/1', [bag], true).
conformance_query(findall_fixed, 'ffx_ok/1', [set], true).
conformance_query(findall_fixed, 'ffx_ok/1', [sum], true).
conformance_query(findall_fixed, 'ffx_ok/1', [sum_none], true).
conformance_query(findall_fixed, 'ffx_ok/1', [max], true).
conformance_query(findall_fixed, 'ffx_ok/1', [min], true).

% bagof_fixed: a constant template with bagof/3 and setof/3, which group the
% answers by the free variable of the goal.
:- dynamic user:bfx_p/2, user:bfx_all/1, user:bfx_set/1, user:bfx_group/2, user:bfx_none/1, user:bfx_ok/1.
user:bfx_p(1, a).
user:bfx_p(2, a).
user:bfx_p(3, b).
user:bfx_all(L) :- bagof(x, V^K^( user:bfx_p(V, K), true ), L).
user:bfx_set(L) :- setof(x, V^K^( user:bfx_p(V, K), true ), L).
user:bfx_group(K, L) :- bagof(x, V^( user:bfx_p(V, K), true ), L).
user:bfx_none(L) :- bagof(x, V^( user:bfx_p(V, c), true ), L).
user:bfx_ok(all) :- user:bfx_all(L), L = [A, B, C], A == x, B == x, C == x.
user:bfx_ok(set) :- user:bfx_set(L), L = [A], A == x.
user:bfx_ok(group) :- user:bfx_group(K, L), K == a, L = [A, B], A == x, B == x.
user:bfx_ok(group_next) :- user:bfx_group(K, L), K == b, L = [A], A == x.
user:bfx_ok(group_split) :- user:bfx_group(K, L), K == a, L = [_].
user:bfx_ok(none) :- user:bfx_none(_).
conformance_program(bagof_fixed, [
    user:bfx_p/2, user:bfx_all/1, user:bfx_set/1, user:bfx_group/2, user:bfx_none/1, user:bfx_ok/1
]).
conformance_query(bagof_fixed, 'bfx_ok/1', [all], true).
conformance_query(bagof_fixed, 'bfx_ok/1', [set], true).
conformance_query(bagof_fixed, 'bfx_ok/1', [group], true).
conformance_query(bagof_fixed, 'bfx_ok/1', [group_next], true).
conformance_query(bagof_fixed, 'bfx_ok/1', [group_split], false).
conformance_query(bagof_fixed, 'bfx_ok/1', [none], false).

user:fsu_alias(S, S) :- aggregate_all(sum(X), ( user:arl_k(X, _), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8) ), S).
user:fsu_share(S, T) :- S = T, aggregate_all(sum(X), ( user:arl_k(X, _), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8) ), S).
user:fsu_empty(S) :- aggregate_all(sum(X), ( user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8), user:arl_k(X, three) ), S).
user:fsu_bound(S) :- aggregate_all(sum(X), ( user:arl_k(X, _), user:arl_clob(1, 2, 3, 4, 5, 6, 7, 8) ), S).
user:fsu_ok(alias) :- user:fsu_alias(S, T), S =:= 3, T =:= 3.
user:fsu_ok(share) :- user:fsu_share(S, T), S =:= 3, T =:= 3.
user:fsu_ok(empty) :- user:fsu_empty(S), S =:= 0.
user:fsu_ok(bound) :- user:fsu_bound(3).
user:fsu_ok(mismatch) :- user:fsu_bound(4).

conformance_program(sum_result, [
    user:arl_clob/8, user:arl_use/8, user:arl_k/2, user:fsu_alias/2, user:fsu_share/2,
    user:fsu_empty/1, user:fsu_bound/1, user:fsu_ok/1
]).
conformance_query(sum_result, 'fsu_ok/1', [alias], true).
conformance_query(sum_result, 'fsu_ok/1', [share], true).
conformance_query(sum_result, 'fsu_ok/1', [empty], true).
conformance_query(sum_result, 'fsu_ok/1', [bound], true).
conformance_query(sum_result, 'fsu_ok/1', [mismatch], false).

% findall_after, findall_nested, count_after: what runs after an aggregate. An
% aggregate succeeds once, also without answers, and the goals after it decide
% whether the clause does: a runtime that learns where to go on only from the
% first answer has nowhere to go when there is none. No query uses an
% aggregate to look at the outcome of another one, but findall_nested, where
% each may have none. Expected answers are true and false in turn, because a
% query that succeeds too early is right for every shape that must succeed.
:- dynamic user:faf_c/2, user:faf_alt/1, user:faf_sub/1, user:faf_nil/1, user:faf_ok/1,
           user:fan_ok/1, user:fcn_ok/1.
user:faf_c(1, one).
user:faf_c(2, two).
user:faf_alt(V) :- findall(X, user:faf_c(X, three), _), user:faf_c(1, two), V = 1.
user:faf_alt(2).
user:faf_sub(L) :- findall(X, user:faf_c(X, three), L).
user:faf_nil([]).

user:faf_ok(none_true) :- findall(X, user:faf_c(X, three), L), L == [].
user:faf_ok(none_value) :- findall(X, user:faf_c(X, three), L), L == [1].
user:faf_ok(none_false) :- findall(X, user:faf_c(X, three), _), user:faf_c(1, two).
user:faf_ok(test_none) :- findall(X, ( X = 1, X > 1 ), L), L == [].
user:faf_ok(test_false) :- findall(X, ( X = 1, X > 1 ), _), user:faf_c(1, two).
user:faf_ok(one_true) :- findall(X, user:faf_c(X, two), L), L = [A], A == 2.
user:faf_ok(one_equal) :- findall(X, user:faf_c(X, two), L), L == [2].
user:faf_ok(one_false) :- findall(X, user:faf_c(X, two), _), user:faf_c(1, two).
user:faf_ok(some_true) :- findall(X, user:faf_c(X, _), L), L = [A, B], A == 1, B == 2.
user:faf_ok(some_false) :- findall(X, user:faf_c(X, _), _), user:faf_c(1, two).
user:faf_ok(clause_2) :- user:faf_alt(V), V =:= 2.
user:faf_ok(clause_1) :- user:faf_alt(V), V =:= 1.
user:faf_ok(redo) :- user:faf_c(N, _), findall(X, user:faf_c(X, three), L), L == [], N =:= 2.
user:faf_ok(redo_end) :- user:faf_c(N, _), findall(X, user:faf_c(X, three), L), L == [], N =:= 3.
user:faf_ok(called) :- user:faf_sub(L), L == [], user:faf_c(1, one).
user:faf_ok(called_false) :- user:faf_sub(_), user:faf_c(1, two).
user:faf_ok(head) :- findall(X, user:faf_c(X, three), L), user:faf_nil(L).
user:faf_ok(two) :- findall(X, user:faf_c(X, three), L), findall(Y, user:faf_c(Y, two), M), L == [], M = [A], A == 2.
user:faf_ok(two_false) :- findall(X, user:faf_c(X, three), _), findall(Y, user:faf_c(Y, two), _), user:faf_c(1, two).
conformance_program(findall_after, [user:faf_c/2, user:faf_alt/1, user:faf_sub/1, user:faf_nil/1, user:faf_ok/1]).
conformance_query(findall_after, 'faf_ok/1', [none_true], true).
conformance_query(findall_after, 'faf_ok/1', [none_value], false).
conformance_query(findall_after, 'faf_ok/1', [none_false], false).
conformance_query(findall_after, 'faf_ok/1', [test_none], true).
conformance_query(findall_after, 'faf_ok/1', [test_false], false).
conformance_query(findall_after, 'faf_ok/1', [one_true], true).
conformance_query(findall_after, 'faf_ok/1', [one_equal], true).
conformance_query(findall_after, 'faf_ok/1', [one_false], false).
conformance_query(findall_after, 'faf_ok/1', [some_true], true).
conformance_query(findall_after, 'faf_ok/1', [some_false], false).
conformance_query(findall_after, 'faf_ok/1', [clause_2], true).
conformance_query(findall_after, 'faf_ok/1', [clause_1], false).
conformance_query(findall_after, 'faf_ok/1', [redo], true).
conformance_query(findall_after, 'faf_ok/1', [redo_end], false).
conformance_query(findall_after, 'faf_ok/1', [called], true).
conformance_query(findall_after, 'faf_ok/1', [called_false], false).
conformance_query(findall_after, 'faf_ok/1', [head], true).
conformance_query(findall_after, 'faf_ok/1', [two], true).
conformance_query(findall_after, 'faf_ok/1', [two_false], false).

user:fan_ok(inner_none) :- findall(N, ( user:faf_c(N, _), findall(Y, user:faf_c(Y, three), M), M == [] ), L), L = [A, B], A == 1, B == 2.
user:fan_ok(inner_false) :- findall(N, ( user:faf_c(N, _), findall(Y, user:faf_c(Y, three), M), M == [] ), _), user:faf_c(1, two).
user:fan_ok(inner_some) :- findall(M, ( user:faf_c(_, _), findall(Y, user:faf_c(Y, two), K), K = [M] ), L), L = [A, B], A == 2, B == 2.
user:fan_ok(outer_none) :- findall(M, ( user:faf_c(_, three), findall(Y, user:faf_c(Y, two), M) ), L), L == [].
user:fan_ok(outer_false) :- findall(M, ( user:faf_c(_, three), findall(Y, user:faf_c(Y, two), M) ), _), user:faf_c(1, two).
user:fan_ok(called) :- findall(N, ( user:faf_c(N, _), user:faf_sub(M), M == [] ), L), L = [A, B], A == 1, B == 2.
user:fan_ok(called_false) :- findall(N, ( user:faf_c(N, _), user:faf_sub(M), M == [] ), _), user:faf_c(1, two).
conformance_program(findall_nested, [user:faf_c/2, user:faf_sub/1, user:fan_ok/1]).
conformance_query(findall_nested, 'fan_ok/1', [inner_none], true).
conformance_query(findall_nested, 'fan_ok/1', [inner_false], false).
conformance_query(findall_nested, 'fan_ok/1', [inner_some], true).
conformance_query(findall_nested, 'fan_ok/1', [outer_none], true).
conformance_query(findall_nested, 'fan_ok/1', [outer_false], false).
conformance_query(findall_nested, 'fan_ok/1', [called], true).
conformance_query(findall_nested, 'fan_ok/1', [called_false], false).

user:fcn_ok(none_true) :- aggregate_all(count, user:faf_c(_, three), N), N =:= 0.
user:fcn_ok(none_false) :- aggregate_all(count, user:faf_c(_, three), _), user:faf_c(1, two).
user:fcn_ok(one_true) :- aggregate_all(count, user:faf_c(_, two), N), N =:= 1.
user:fcn_ok(one_false) :- aggregate_all(count, user:faf_c(_, two), _), user:faf_c(1, two).
conformance_program(count_after, [user:faf_c/2, user:fcn_ok/1]).
conformance_query(count_after, 'fcn_ok/1', [none_true], true).
conformance_query(count_after, 'fcn_ok/1', [none_false], false).
conformance_query(count_after, 'fcn_ok/1', [one_true], true).
conformance_query(count_after, 'fcn_ok/1', [one_false], false).

% findall_term, count_term: the result of an aggregate is written as a term in
% the clause. The term is unified with the result after the last answer, so its
% variables get their values and a term that does not match fails.
:- dynamic user:fot_ok/1, user:cot_ok/1.
user:fot_ok(one) :- findall(X, user:faf_c(X, two), [A]), A == 2.
user:fot_ok(one_wrong) :- findall(X, user:faf_c(X, two), [A]), A == 1.
user:fot_ok(two) :- findall(X, user:faf_c(X, _), [A, B]), A == 1, B == 2.
user:fot_ok(tail) :- findall(X, user:faf_c(X, _), [_|T]), T = [B], B == 2.
user:fot_ok(short) :- findall(X, user:faf_c(X, _), [_]).
user:fot_ok(nil) :- findall(X, user:faf_c(X, three), []).
user:fot_ok(nil_some) :- findall(X, user:faf_c(X, two), []).
user:fot_ok(some_nil) :- findall(X, user:faf_c(X, three), [_]).
user:fot_ok(known) :- A = 2, findall(X, user:faf_c(X, two), [A]).
user:fot_ok(known_wrong) :- A = 1, findall(X, user:faf_c(X, two), [A]).
user:fot_ok(struct) :- findall(f(X, Y), user:faf_c(X, Y), [f(A, B)|_]), A == 1, B == one.
user:fot_ok(template) :- findall(X, user:faf_c(X, two), [X]), X == 2.
user:fot_ok(cond) :- ( findall(X, user:faf_c(X, three), []) -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:fot_ok(cond_else) :- ( findall(X, user:faf_c(X, two), []) -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:fot_ok(branch) :- ( user:faf_c(1, one) -> findall(X, user:faf_c(X, two), [A]) ; A = 1 ), A == 2.
user:fot_ok(inner) :- findall(K, ( user:faf_c(1, _), findall(Y, user:faf_c(Y, two), [K]) ), L), L = [A], A == 2.
user:fot_ok(inner_wrong) :- findall(K, ( user:faf_c(1, _), findall(Y, user:faf_c(Y, two), [K, _]) ), L), L = [_].
user:fot_ok(redo) :- user:faf_c(N, _), findall(X, user:faf_c(X, two), [N]), N == 2.
conformance_program(findall_term, [user:faf_c/2, user:fot_ok/1]).
conformance_query(findall_term, 'fot_ok/1', [one], true).
conformance_query(findall_term, 'fot_ok/1', [one_wrong], false).
conformance_query(findall_term, 'fot_ok/1', [two], true).
conformance_query(findall_term, 'fot_ok/1', [tail], true).
conformance_query(findall_term, 'fot_ok/1', [short], false).
conformance_query(findall_term, 'fot_ok/1', [nil], true).
conformance_query(findall_term, 'fot_ok/1', [nil_some], false).
conformance_query(findall_term, 'fot_ok/1', [some_nil], false).
conformance_query(findall_term, 'fot_ok/1', [known], true).
conformance_query(findall_term, 'fot_ok/1', [known_wrong], false).
conformance_query(findall_term, 'fot_ok/1', [struct], true).
conformance_query(findall_term, 'fot_ok/1', [template], true).
conformance_query(findall_term, 'fot_ok/1', [cond], true).
conformance_query(findall_term, 'fot_ok/1', [cond_else], false).
conformance_query(findall_term, 'fot_ok/1', [branch], true).
conformance_query(findall_term, 'fot_ok/1', [inner], true).
conformance_query(findall_term, 'fot_ok/1', [inner_wrong], false).
conformance_query(findall_term, 'fot_ok/1', [redo], true).

user:cot_ok(count) :- aggregate_all(count, user:faf_c(_, _), 2).
user:cot_ok(count_wrong) :- aggregate_all(count, user:faf_c(_, _), 3).
user:cot_ok(none) :- aggregate_all(count, user:faf_c(_, three), 0).
user:cot_ok(none_wrong) :- aggregate_all(count, user:faf_c(_, three), 1).
conformance_program(count_term, [user:faf_c/2, user:cot_ok/1]).
conformance_query(count_term, 'cot_ok/1', [count], true).
conformance_query(count_term, 'cot_ok/1', [count_wrong], false).
conformance_query(count_term, 'cot_ok/1', [none], true).
conformance_query(count_term, 'cot_ok/1', [none_wrong], false).

% agg_inner: aggregate_all/3 inside a branch, a negation or the goal of another
% aggregate. It was a call to a predicate of that name, which only Rust has.
:- dynamic user:agi_ok/1, user:bgi_ok/1.
user:agi_ok(count) :- ( aggregate_all(count, user:faf_c(_, two), N), N =:= 1 -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:agi_ok(count_else) :- ( aggregate_all(count, user:faf_c(_, two), N), N =:= 2 -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:agi_ok(zero) :- ( aggregate_all(count, user:faf_c(_, three), N), N =:= 0 -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:agi_ok(zero_else) :- ( aggregate_all(count, user:faf_c(_, three), N), N > 0 -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:agi_ok(then_arm) :- ( user:faf_c(1, one) -> aggregate_all(count, user:faf_c(_, _), N) ; N = 0 ), N =:= 2.
user:agi_ok(else_arm) :- ( user:faf_c(1, two) -> N = 0 ; aggregate_all(count, user:faf_c(_, _), N) ), user:faf_c(N, two).
user:agi_ok(or_arm) :- ( user:faf_c(1, two) ; aggregate_all(count, user:faf_c(_, _), N), N =:= 2 ), user:faf_c(2, two).
user:agi_ok(sum) :- ( aggregate_all(sum(X), user:faf_c(X, _), S), S =:= 3 -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:agi_ok(sum_expr) :- ( aggregate_all(sum(X * 2), user:faf_c(X, _), S), S =:= 6 -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:agi_ok(max) :- ( aggregate_all(max(X), user:faf_c(X, _), M), M =:= 2 -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:agi_ok(max_expr) :- ( aggregate_all(max(10 - X), user:faf_c(X, _), M), M =:= 9 -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:agi_ok(max_none) :- ( aggregate_all(max(X), user:faf_c(X, three), _) -> user:faf_c(1, two) ; user:faf_c(1, one) ).
user:agi_ok(min) :- ( aggregate_all(min(X), user:faf_c(X, _), M), M =:= 1 -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:agi_ok(bag) :- ( aggregate_all(bag(X), user:faf_c(X, _), L), L = [A, B], A =:= 1, B =:= 2 -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:agi_ok(set) :- ( aggregate_all(set(X), ( user:faf_c(X, _) ; user:faf_c(X, one) ), L), L = [A, B], A =:= 1, B =:= 2 -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:agi_ok(term) :- ( aggregate_all(count, user:faf_c(_, _), 2) -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:agi_ok(term_wrong) :- ( aggregate_all(count, user:faf_c(_, _), 3) -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:agi_ok(once) :- once(( user:faf_c(_, T), aggregate_all(count, user:faf_c(_, T), N) )), N =:= 1.
user:agi_ok(not) :- \+ ( aggregate_all(count, user:faf_c(_, three), N), N > 0 ).
user:agi_ok(not_wrong) :- \+ ( aggregate_all(count, user:faf_c(_, two), N), N > 0 ).
user:agi_ok(forall) :- forall(user:faf_c(_, T), ( aggregate_all(count, user:faf_c(_, T), N), N =:= 1 )).
user:agi_ok(in_findall) :- findall(N, ( user:faf_c(_, T), aggregate_all(count, user:faf_c(_, T), N) ), L), L = [A, B], A =:= 1, B =:= 1.
user:agi_ok(in_count) :- aggregate_all(count, ( user:faf_c(_, T), aggregate_all(count, user:faf_c(_, T), N), N =:= 1 ), C), C =:= 2.
user:agi_ok(in_findall_none) :- findall(N, ( user:faf_c(_, three), aggregate_all(count, user:faf_c(_, _), N) ), L), L == [].
user:agi_ok(findall_in) :- ( aggregate_all(count, ( user:faf_c(_, T), findall(Y, user:faf_c(Y, T), [_]) ), N), N =:= 2 -> user:faf_c(1, one) ; user:faf_c(1, two) ).
user:agi_ok(redo) :- user:faf_c(K, _), ( aggregate_all(count, user:faf_c(_, _), N), N =:= K -> true ; user:faf_c(1, two) ), K =:= 2.
user:agi_ok(redo_none) :- user:faf_c(K, _), ( aggregate_all(count, user:faf_c(_, _), N), N < K -> true ; user:faf_c(1, two) ).
user:agi_ok(after) :- ( aggregate_all(count, user:faf_c(_, _), N), user:faf_c(N, T) -> user:faf_c(M, T) ; M = 0 ), M =:= 2.
conformance_program(agg_inner, [user:faf_c/2, user:agi_ok/1]).
conformance_query(agg_inner, 'agi_ok/1', [count], true).
conformance_query(agg_inner, 'agi_ok/1', [count_else], false).
conformance_query(agg_inner, 'agi_ok/1', [zero], true).
conformance_query(agg_inner, 'agi_ok/1', [zero_else], false).
conformance_query(agg_inner, 'agi_ok/1', [then_arm], true).
conformance_query(agg_inner, 'agi_ok/1', [else_arm], true).
conformance_query(agg_inner, 'agi_ok/1', [or_arm], true).
conformance_query(agg_inner, 'agi_ok/1', [sum], true).
conformance_query(agg_inner, 'agi_ok/1', [sum_expr], true).
conformance_query(agg_inner, 'agi_ok/1', [max], true).
conformance_query(agg_inner, 'agi_ok/1', [max_expr], true).
conformance_query(agg_inner, 'agi_ok/1', [max_none], true).
conformance_query(agg_inner, 'agi_ok/1', [min], true).
conformance_query(agg_inner, 'agi_ok/1', [bag], true).
conformance_query(agg_inner, 'agi_ok/1', [set], true).
conformance_query(agg_inner, 'agi_ok/1', [term], true).
conformance_query(agg_inner, 'agi_ok/1', [term_wrong], false).
conformance_query(agg_inner, 'agi_ok/1', [once], true).
conformance_query(agg_inner, 'agi_ok/1', [not], true).
conformance_query(agg_inner, 'agi_ok/1', [not_wrong], false).
conformance_query(agg_inner, 'agi_ok/1', [forall], true).
conformance_query(agg_inner, 'agi_ok/1', [in_findall], true).
conformance_query(agg_inner, 'agi_ok/1', [in_count], true).
conformance_query(agg_inner, 'agi_ok/1', [in_findall_none], true).
conformance_query(agg_inner, 'agi_ok/1', [findall_in], true).
conformance_query(agg_inner, 'agi_ok/1', [redo], true).
conformance_query(agg_inner, 'agi_ok/1', [redo_none], false).
conformance_query(agg_inner, 'agi_ok/1', [after], true).

% bagof_term: bagof/3 and setof/3 around a findall/3 whose result is written as
% a term. The variable that the compiler puts there must not become a variable
% to group by (bag_split, set_split).
:- dynamic user:bgt_p/1, user:bgt_q/2, user:bgt_bag/1, user:bgt_set/1, user:bgt_hat/1, user:bgt_ok/1.
user:bgt_p(a).
user:bgt_p(b).
user:bgt_q(a, a).
user:bgt_q(b, b).
user:bgt_bag(L) :- bagof(X, ( user:bgt_p(X), findall(Y, user:bgt_q(X, Y), [X]) ), L).
user:bgt_set(L) :- setof(X, ( user:bgt_p(X), findall(Y, user:bgt_q(X, Y), [X]) ), L).
user:bgt_hat(L) :- bagof(X, K^( user:bgt_q(X, K), findall(Y, user:bgt_q(X, Y), [K]) ), L).
user:bgt_ok(bag) :- user:bgt_bag(L), L = [A, B], A == a, B == b.
user:bgt_ok(bag_split) :- user:bgt_bag(L), L = [_].
user:bgt_ok(set) :- user:bgt_set(L), L = [A, B], A == a, B == b.
user:bgt_ok(set_split) :- user:bgt_set(L), L = [_].
user:bgt_ok(hat) :- user:bgt_hat(L), L = [A, B], A == a, B == b.
conformance_program(bagof_term, [
    user:bgt_p/1, user:bgt_q/2, user:bgt_bag/1, user:bgt_set/1, user:bgt_hat/1, user:bgt_ok/1
]).
conformance_query(bagof_term, 'bgt_ok/1', [bag], true).
conformance_query(bagof_term, 'bgt_ok/1', [bag_split], false).
conformance_query(bagof_term, 'bgt_ok/1', [set], true).
conformance_query(bagof_term, 'bgt_ok/1', [set_split], false).
conformance_query(bagof_term, 'bgt_ok/1', [hat], true).

% agg_expr: aggregate_all/3 evaluates the expression of sum/1, max/1 and min/1.
% (No max of an expression without answers: SWI-Prolog 9 gives the expression.)
:- dynamic user:agx_ok/1.
user:agx_ok(sum) :- aggregate_all(sum(X * 2), user:faf_c(X, _), S), S =:= 6.
user:agx_ok(sum_none) :- aggregate_all(sum(X * 2), user:faf_c(X, three), S), S =:= 0.
user:agx_ok(sum_term) :- aggregate_all(sum(X * 2), user:faf_c(X, _), 6).
user:agx_ok(max) :- aggregate_all(max(10 - X), user:faf_c(X, _), M), M =:= 9.
user:agx_ok(min) :- aggregate_all(min(10 - X), user:faf_c(X, _), M), M =:= 8.
user:agx_ok(outside) :- user:faf_c(K, two), aggregate_all(sum(X + K), user:faf_c(X, _), S), S =:= 7.
user:agx_ok(plain) :- aggregate_all(max(X), user:faf_c(X, _), M), M =:= 2.
user:agx_ok(plain_none) :- aggregate_all(max(X), user:faf_c(X, three), _).
conformance_program(agg_expr, [user:faf_c/2, user:agx_ok/1]).
conformance_query(agg_expr, 'agx_ok/1', [sum], true).
conformance_query(agg_expr, 'agx_ok/1', [sum_none], true).
conformance_query(agg_expr, 'agx_ok/1', [sum_term], true).
conformance_query(agg_expr, 'agx_ok/1', [max], true).
conformance_query(agg_expr, 'agx_ok/1', [min], true).
conformance_query(agg_expr, 'agx_ok/1', [outside], true).
conformance_query(agg_expr, 'agx_ok/1', [plain], true).
conformance_query(agg_expr, 'agx_ok/1', [plain_none], false).

% bagof_inner: the same for bagof/3 and setof/3.
user:bgi_ok(bag) :- ( bagof(X, user:bgt_p(X), L), L = [A, B], A == a, B == b -> user:bgt_p(a) ; user:bgt_p(c) ).
user:bgi_ok(bag_none) :- ( bagof(X, user:bgt_q(X, c), _) -> user:bgt_p(c) ; user:bgt_p(a) ).
user:bgi_ok(bag_else) :- ( user:bgt_p(c) -> L = [] ; bagof(X, user:bgt_p(X), L) ), L = [A, _], A == a.
user:bgi_ok(set) :- ( setof(X, ( user:bgt_p(X) ; user:bgt_p(X) ), L), L = [_, B], B == b -> user:bgt_p(a) ; user:bgt_p(c) ).
user:bgi_ok(hat) :- ( bagof(X, K^( user:bgt_q(X, K), true ), L), L = [_, B], B == b -> user:bgt_p(a) ; user:bgt_p(c) ).
user:bgi_ok(in_findall) :- findall(L, ( user:bgt_p(K), bagof(X, user:bgt_q(X, K), L) ), Ls), Ls = [[A], [B]], A == a, B == b.
user:bgi_ok(in_findall_none) :- findall(L, ( user:bgt_p(_), bagof(X, user:bgt_q(X, c), L) ), Ls), Ls == [].
user:bgi_ok(count_in) :- bagof(N, X^K^( user:bgt_p(X), aggregate_all(count, user:bgt_q(X, K), N) ), L), L = [A, B], A =:= 1, B =:= 1.
user:bgi_ok(not) :- \+ setof(X, user:bgt_q(X, c), _).
conformance_program(bagof_inner, [user:bgt_p/1, user:bgt_q/2, user:bgi_ok/1]).
conformance_query(bagof_inner, 'bgi_ok/1', [bag], true).
conformance_query(bagof_inner, 'bgi_ok/1', [bag_none], true).
conformance_query(bagof_inner, 'bgi_ok/1', [bag_else], true).
conformance_query(bagof_inner, 'bgi_ok/1', [set], true).
conformance_query(bagof_inner, 'bgi_ok/1', [hat], true).
conformance_query(bagof_inner, 'bgi_ok/1', [in_findall], true).
conformance_query(bagof_inner, 'bgi_ok/1', [in_findall_none], true).
conformance_query(bagof_inner, 'bgi_ok/1', [count_in], true).
conformance_query(bagof_inner, 'bgi_ok/1', [not], true).

% agg_num: which number sum/1, max/1 and min/1 give: an integer or a float, as
% is/2 has it, and the one that was picked. set/1 sorts. agg_big: beyond 2^53,
% where a float is not exact.
:- dynamic user:agn_x/2, user:agn_ok/1, user:agb_x/2, user:agb_ok/1.
user:agn_x(half, 1).
user:agn_x(half, 2.5).
user:agn_x(whole, 1).
user:agn_x(whole, 2.0).
user:agn_x(high, 1.5).
user:agn_x(high, 3).
user:agn_x(high, 2.5).
user:agn_x(low, 2.5).
user:agn_x(low, 1).
user:agn_x(low, 1.5).
user:agn_x(atoms, c).
user:agn_x(atoms, b).
user:agn_x(atoms, a).
user:agn_x(atoms, c).
user:agn_x(atoms, b).
user:agn_x(ints, 3).
user:agn_x(ints, 1).
user:agn_x(ints, 2).
user:agn_x(ints, 3).
user:agn_x(tie_int, 2).
user:agn_x(tie_int, 2.0).
user:agn_x(tie_float, 2.0).
user:agn_x(tie_float, 2).
user:agn_ok(sum_half) :- aggregate_all(sum(X), user:agn_x(half, X), S), S == 3.5.
user:agn_ok(sum_whole) :- aggregate_all(sum(X), user:agn_x(whole, X), S), S == 3.0.
user:agn_ok(sum_ints) :- aggregate_all(sum(X), user:agn_x(ints, X), S), S == 9.
user:agn_ok(max_int) :- aggregate_all(max(X), user:agn_x(high, X), M), M == 3.
user:agn_ok(max_float) :- aggregate_all(max(X), user:agn_x(low, X), M), M == 2.5.
user:agn_ok(min_int) :- aggregate_all(min(X), user:agn_x(low, X), M), M == 1.
user:agn_ok(min_float) :- aggregate_all(min(X), user:agn_x(high, X), M), M == 1.5.
user:agn_ok(tie_max_int) :- aggregate_all(max(X), user:agn_x(tie_int, X), M), M == 2.0.
user:agn_ok(tie_max_float) :- aggregate_all(max(X), user:agn_x(tie_float, X), M), M == 2.0.
user:agn_ok(tie_min_int) :- aggregate_all(min(X), user:agn_x(tie_int, X), M), M == 2.0.
user:agn_ok(tie_min_float) :- aggregate_all(min(X), user:agn_x(tie_float, X), M), M == 2.0.
user:agn_ok(max_none) :- aggregate_all(max(X), user:agn_x(none, X), _).
user:agn_ok(min_none) :- aggregate_all(min(X), user:agn_x(none, X), _).
user:agn_ok(set_atoms) :- aggregate_all(set(X), user:agn_x(atoms, X), L), L = [A, B, C], A == a, B == b, C == c.
user:agn_ok(set_ints) :- aggregate_all(set(X), user:agn_x(ints, X), L), L = [A, B, C], A == 1, B == 2, C == 3.
conformance_program(agg_num, [user:agn_x/2, user:agn_ok/1]).
conformance_query(agg_num, 'agn_ok/1', [sum_half], true).
conformance_query(agg_num, 'agn_ok/1', [sum_whole], true).
conformance_query(agg_num, 'agn_ok/1', [sum_ints], true).
conformance_query(agg_num, 'agn_ok/1', [max_int], true).
conformance_query(agg_num, 'agn_ok/1', [max_float], true).
conformance_query(agg_num, 'agn_ok/1', [min_int], true).
conformance_query(agg_num, 'agn_ok/1', [min_float], true).
conformance_query(agg_num, 'agn_ok/1', [tie_max_int], true).
conformance_query(agg_num, 'agn_ok/1', [tie_max_float], true).
conformance_query(agg_num, 'agn_ok/1', [tie_min_int], true).
conformance_query(agg_num, 'agn_ok/1', [tie_min_float], true).
conformance_query(agg_num, 'agn_ok/1', [max_none], false).
conformance_query(agg_num, 'agn_ok/1', [min_none], false).
conformance_query(agg_num, 'agn_ok/1', [set_atoms], true).
conformance_query(agg_num, 'agn_ok/1', [set_ints], true).
user:agb_x(one, 9007199254740993).
user:agb_x(up, 9007199254740992).
user:agb_x(up, 9007199254740993).
user:agb_x(down, 9007199254740993).
user:agb_x(down, 9007199254740992).
% An integer is compared with a float as a float: these two are equal then,
% so it is the float, as for 2 and 2.0. The third is less than the float.
user:agb_x(mix_int, 9007199254740993).
user:agb_x(mix_int, 9007199254740992.0).
user:agb_x(mix_float, 9007199254740992.0).
user:agb_x(mix_float, 9007199254740993).
user:agb_x(mix_less, 9007199254740992.0).
user:agb_x(mix_less, 9007199254740991).
user:agb_ok(sum) :- aggregate_all(sum(X), user:agb_x(one, X), S), S == 9007199254740993.
user:agb_ok(max_up) :- aggregate_all(max(X), user:agb_x(up, X), M), M == 9007199254740993.
user:agb_ok(max_down) :- aggregate_all(max(X), user:agb_x(down, X), M), M == 9007199254740993.
user:agb_ok(min_up) :- aggregate_all(min(X), user:agb_x(up, X), M), M == 9007199254740992.
user:agb_ok(min_down) :- aggregate_all(min(X), user:agb_x(down, X), M), M == 9007199254740992.
user:agb_ok(mix_max_int) :- aggregate_all(max(X), user:agb_x(mix_int, X), M), M == 9007199254740992.0.
user:agb_ok(mix_max_float) :- aggregate_all(max(X), user:agb_x(mix_float, X), M), M == 9007199254740992.0.
user:agb_ok(mix_min_int) :- aggregate_all(min(X), user:agb_x(mix_int, X), M), M == 9007199254740992.0.
user:agb_ok(mix_min_float) :- aggregate_all(min(X), user:agb_x(mix_float, X), M), M == 9007199254740992.0.
user:agb_ok(mix_less) :- aggregate_all(min(X), user:agb_x(mix_less, X), M), M == 9007199254740991.
user:agb_ok(rounded) :- aggregate_all(sum(X), user:agb_x(one, X), S), S == 9007199254740992.
conformance_program(agg_big, [user:agb_x/2, user:agb_ok/1]).
conformance_query(agg_big, 'agb_ok/1', [sum], true).
conformance_query(agg_big, 'agb_ok/1', [max_up], true).
conformance_query(agg_big, 'agb_ok/1', [max_down], true).
conformance_query(agg_big, 'agb_ok/1', [min_up], true).
conformance_query(agg_big, 'agb_ok/1', [min_down], true).
conformance_query(agg_big, 'agb_ok/1', [mix_max_int], true).
conformance_query(agg_big, 'agb_ok/1', [mix_max_float], true).
conformance_query(agg_big, 'agb_ok/1', [mix_min_int], true).
conformance_query(agg_big, 'agb_ok/1', [mix_min_float], true).
conformance_query(agg_big, 'agb_ok/1', [mix_less], true).
conformance_query(agg_big, 'agb_ok/1', [rounded], false).

% bagof_sum: a bagof/3 or setof/3 around an aggregate with an expression groups
% by K only, not by the variables of the expression. F is bound outside.
:- dynamic user:bgs_w/2, user:bgs_q/2, user:bgs_bag/3, user:bgs_set/3, user:bgs_all/2, user:bgs_ok/1.
user:bgs_w(k1, c).
user:bgs_w(k2, b).
user:bgs_w(k1, a).
user:bgs_q(a, 1).
user:bgs_q(a, 2).
user:bgs_q(b, 3).
user:bgs_q(c, 4).
user:bgs_bag(F, K, L) :- bagof(X-S, ( user:bgs_w(K, X), aggregate_all(sum(Y * F), user:bgs_q(X, Y), S) ), L).
user:bgs_set(F, K, L) :- setof(X-S, ( user:bgs_w(K, X), aggregate_all(sum(Y * F), user:bgs_q(X, Y), S) ), L).
user:bgs_all(F, L) :- bagof(S, K^X^( user:bgs_w(K, X), aggregate_all(max(Y * F), user:bgs_q(X, Y), S) ), L).
user:bgs_ok(bag) :- user:bgs_bag(2, K, L), K == k1, L = [X1-S1, X2-S2], X1 == c, S1 =:= 8, X2 == a, S2 =:= 6.
user:bgs_ok(bag_next) :- user:bgs_bag(2, K, L), K == k2, L = [X-S], X == b, S =:= 6.
user:bgs_ok(bag_split) :- user:bgs_bag(2, K, L), K == k1, L = [_].
user:bgs_ok(set) :- user:bgs_set(2, K, L), K == k1, L = [X1-S1, X2-S2], X1 == a, S1 =:= 6, X2 == c, S2 =:= 8.
user:bgs_ok(set_next) :- user:bgs_set(2, K, L), K == k2, L = [X-S], X == b, S =:= 6.
user:bgs_ok(set_split) :- user:bgs_set(2, K, L), K == k1, L = [_].
user:bgs_ok(all) :- user:bgs_all(2, L), L = [A, B, C], A =:= 8, B =:= 6, C =:= 4.
conformance_program(bagof_sum, [
    user:bgs_w/2, user:bgs_q/2, user:bgs_bag/3, user:bgs_set/3, user:bgs_all/2, user:bgs_ok/1
]).
conformance_query(bagof_sum, 'bgs_ok/1', [bag], true).
conformance_query(bagof_sum, 'bgs_ok/1', [bag_next], true).
conformance_query(bagof_sum, 'bgs_ok/1', [bag_split], false).
conformance_query(bagof_sum, 'bgs_ok/1', [set], true).
conformance_query(bagof_sum, 'bgs_ok/1', [set_next], true).
conformance_query(bagof_sum, 'bgs_ok/1', [set_split], false).
conformance_query(bagof_sum, 'bgs_ok/1', [all], true).

% bagof_result: the result of an inner aggregate is a free variable of the
% outer goal, so bagof/3 and setof/3 group by it, unless ^/2 has it.
:- dynamic user:bgr_p/1, user:bgr_q/2, user:bgr_n/2, user:bgr_find/2, user:bgr_set/2,
           user:bgr_count/2, user:bgr_own/1, user:bgr_nested/2, user:bgr_hat/1, user:bgr_ok/1.
user:bgr_p(a).
user:bgr_p(b).
user:bgr_p(c).
user:bgr_q(a, 2).
user:bgr_q(b, 1).
user:bgr_q(c, 2).
user:bgr_n(a, 7).
user:bgr_n(a, 8).
user:bgr_n(b, 7).
user:bgr_n(c, 8).
user:bgr_n(c, 9).
user:bgr_find(K, L) :- bagof(X, ( user:bgr_p(X), findall(Y, user:bgr_q(X, Y), K) ), L).
user:bgr_set(K, L) :- setof(X, ( user:bgr_p(X), findall(Y, user:bgr_q(X, Y), K) ), L).
user:bgr_count(K, L) :- bagof(X, ( user:bgr_p(X), aggregate_all(count, user:bgr_n(X, _), K) ), L).
user:bgr_own(L) :- bagof(X, ( user:bgr_p(X), findall(Y, user:bgr_q(X, Y), _) ), L).
user:bgr_nested(K, L) :- bagof(X, ( user:bgr_p(X), bagof(Y, user:bgr_q(X, Y), K) ), L).
user:bgr_hat(L) :- bagof(X, K^( user:bgr_p(X), findall(Y, user:bgr_q(X, Y), K) ), L).
user:bgr_ok(find) :- user:bgr_find(K, L), K = [V], V =:= 1, L = [X], X == b.
user:bgr_ok(find_first) :- once(user:bgr_find(K, _)), K = [V], V =:= 1.
user:bgr_ok(find_next) :- user:bgr_find(K, L), K = [V], V =:= 2, L = [A, B], A == a, B == c.
user:bgr_ok(find_split) :- user:bgr_find(K, L), K = [V], V =:= 2, L = [_].
user:bgr_ok(set) :- user:bgr_set(K, L), K = [V], V =:= 1, L = [X], X == b.
user:bgr_ok(set_next) :- user:bgr_set(K, L), K = [V], V =:= 2, L = [A, B], A == a, B == c.
user:bgr_ok(count) :- user:bgr_count(K, L), K =:= 1, L = [X], X == b.
user:bgr_ok(count_next) :- user:bgr_count(K, L), K =:= 2, L = [A, B], A == a, B == c.
user:bgr_ok(count_split) :- user:bgr_count(K, L), K =:= 2, L = [_].
user:bgr_ok(own) :- user:bgr_own(L), L = [X], X == b.
user:bgr_ok(own_next) :- user:bgr_own(L), L = [A, B], A == a, B == c.
user:bgr_ok(nested) :- user:bgr_nested(K, L), K = [V], V =:= 1, L = [X], X == b.
user:bgr_ok(nested_next) :- user:bgr_nested(K, L), K = [V], V =:= 2, L = [A, B], A == a, B == c.
user:bgr_ok(hat) :- user:bgr_hat(L), L = [A, B, C], A == a, B == b, C == c.
conformance_program(bagof_result, [
    user:bgr_p/1, user:bgr_q/2, user:bgr_n/2, user:bgr_find/2, user:bgr_set/2, user:bgr_count/2,
    user:bgr_own/1, user:bgr_nested/2, user:bgr_hat/1, user:bgr_ok/1
]).
conformance_query(bagof_result, 'bgr_ok/1', [find], true).
conformance_query(bagof_result, 'bgr_ok/1', [find_first], true).
conformance_query(bagof_result, 'bgr_ok/1', [find_next], true).
conformance_query(bagof_result, 'bgr_ok/1', [find_split], false).
conformance_query(bagof_result, 'bgr_ok/1', [set], true).
conformance_query(bagof_result, 'bgr_ok/1', [set_next], true).
conformance_query(bagof_result, 'bgr_ok/1', [count], true).
conformance_query(bagof_result, 'bgr_ok/1', [count_next], true).
conformance_query(bagof_result, 'bgr_ok/1', [count_split], false).
conformance_query(bagof_result, 'bgr_ok/1', [own], true).
conformance_query(bagof_result, 'bgr_ok/1', [own_next], true).
conformance_query(bagof_result, 'bgr_ok/1', [nested], true).
conformance_query(bagof_result, 'bgr_ok/1', [nested_next], true).
conformance_query(bagof_result, 'bgr_ok/1', [hat], true).

% ============================================================
% make_term — a term built, or taken apart, with =../2 and functor/3 when the
% clause proves that the result is unbound (var(T)) and the name bound. The
% shared compiler has an instruction for that which most targets do not know.
% In the shapes univ ... two a call binds T first, from inside a term.
% ============================================================
:- dynamic user:mkt_c/1, user:mkt_name/1, user:mkt_new/1, user:mkt_ok/1.
:- style_check(-no_effect).    % var(T) of a new T
user:mkt_c(f(g(1))).
user:mkt_name(g).
user:mkt_name(h).
user:mkt_new(T) :- var(T), N = g, T =.. [N, 1].
user:mkt_new(T) :- var(T), N = h, functor(T, N, 1).
user:mkt_ok(univ) :- var(T), N = g, user:mkt_c(f(T)), T =.. [N, A], A =:= 1.
user:mkt_ok(univ_name) :- var(T), N = h, user:mkt_c(f(T)), T =.. [N, _].
user:mkt_ok(univ_arity) :- var(T), N = g, user:mkt_c(f(T)), T =.. [N, _, _].
user:mkt_ok(functor) :- var(T), N = g, user:mkt_c(f(T)), functor(T, N, 1), T = g(A), A =:= 1.
user:mkt_ok(functor_name) :- var(T), N = h, user:mkt_c(f(T)), functor(T, N, 1).
user:mkt_ok(make) :- var(T), N = g, T =.. [N, 7], T = g(A), A =:= 7.
user:mkt_ok(make_arg) :- var(T), N = g, T =.. [N, 7], T = g(8).
user:mkt_ok(make_share) :- var(T), N = g, T =.. [N, X, X], T = g(3, Y), Y =:= 3.
user:mkt_ok(make_atom) :- var(T), N = g, T =.. [N], T == g.
user:mkt_ok(make_functor) :- var(T), N = g, functor(T, N, 2), T = g(1, B), B = 2, B =:= 2.
user:mkt_ok(make_functor_arity) :- var(T), N = g, functor(T, N, 2), T = g(_).
user:mkt_ok(take) :- T = g(5, x), T =.. [N, A, _], N == g, A =:= 5.
user:mkt_ok(take_name) :- T = g(5, x), T =.. [h, _, _].
user:mkt_ok(take_functor) :- T = g(5, x), functor(T, N, A), N == g, A =:= 2.
user:mkt_ok(take_functor_arity) :- T = g(5, x), functor(T, g, 3).
% What is built and what is taken apart share their variables, with the
% instruction (after var(T)) and with the builtin.
user:mkt_ok(round_univ) :- T = g(1, h(X), X), T =.. L, U =.. L, U = g(A, h(3), B), A =:= 1, B =:= 3.
user:mkt_ok(round_functor) :- T = g(1, 2), functor(T, N, A), functor(U, N, A), U = g(5, 6), functor(U, M, B), M == g, B =:= 2.
user:mkt_ok(later_arg) :- var(T), N = g, T =.. [N, X], X = 4, T = g(Y), Y =:= 4.
user:mkt_ok(later_term) :- var(T), N = g, T =.. [N, X], T = g(4), X =:= 4.
user:mkt_ok(later_call) :- user:mkt_name(N), T =.. [N, X, X], X = 4, T = g(Y, Z), Y =:= 4, Z =:= 4.
user:mkt_ok(later_take) :- T = g(X, X), T =.. [_, A, B], A = 4, X =:= 4, B =:= 4.
user:mkt_ok(later_functor) :- var(T), N = g, functor(T, N, 1), T = g(X), X = 4, T = g(Y), Y =:= 4.
user:mkt_ok(next_clause) :- user:mkt_new(T), T = h(_).
user:mkt_ok(next_name) :- user:mkt_name(N), T =.. [N, 1], T = h(_).
user:mkt_ok(next_none) :- user:mkt_new(T), T = g(2).
user:mkt_ok(bound_arg) :- T = g(1), user:mkt_name(N), T =.. [N, 2].
user:mkt_ok(number) :- T =.. [7], T =:= 7, functor(U, 7, 0), U =:= 7, U =.. [A], A =:= 7, functor(U, B, C), B =:= 7, C =:= 0.
user:mkt_ok(list_term) :- T = [1, 2], T =.. [_, H, _], H =:= 1, functor(T, _, A), A =:= 2.
% T is unbound at first, but U is the same variable.
user:mkt_ok(alias) :- var(T), T = U, U = g(1), N = g, T =.. [N, A], A =:= 1.
user:mkt_ok(alias_call) :- T = U, var(T), user:mkt_c(f(U)), N = g, T =.. [N, A], A =:= 1.
user:mkt_ok(alias_inside) :- S = g(T), var(T), S =.. [g, h(1)], N = h, T =.. [N, A], A =:= 1.
user:mkt_ok(alias_name) :- T = U, var(T), U = g(1), N = h, functor(T, N, 1).
% SWI-Prolog raises an error for these. There must be no answer.
user:mkt_ok(open_list) :- L = [g|_], _ =.. L.
user:mkt_ok(open_name) :- _ =.. [_, 1].
user:mkt_ok(term_name) :- N = g(1), _ =.. [N, 1].
user:mkt_ok(open_only) :- _ =.. [_].
user:mkt_ok(term_only) :- N = g(1), _ =.. [N].
user:mkt_ok(number_name) :- var(T), N is 3 + 4, T =.. [N, 1].
user:mkt_ok(open_zero) :- functor(_, _, 0).
user:mkt_ok(term_zero) :- N = g(1), functor(_, N, 0).
user:mkt_ok(open_arity) :- functor(_, g, _).
:- style_check(+no_effect).
conformance_program(make_term, [user:mkt_c/1, user:mkt_name/1, user:mkt_new/1, user:mkt_ok/1]).
conformance_query(make_term, 'mkt_ok/1', [univ], true).
conformance_query(make_term, 'mkt_ok/1', [univ_name], false).
conformance_query(make_term, 'mkt_ok/1', [univ_arity], false).
conformance_query(make_term, 'mkt_ok/1', [functor], true).
conformance_query(make_term, 'mkt_ok/1', [functor_name], false).
conformance_query(make_term, 'mkt_ok/1', [make], true).
conformance_query(make_term, 'mkt_ok/1', [make_arg], false).
conformance_query(make_term, 'mkt_ok/1', [make_share], true).
conformance_query(make_term, 'mkt_ok/1', [make_atom], true).
conformance_query(make_term, 'mkt_ok/1', [make_functor], true).
conformance_query(make_term, 'mkt_ok/1', [make_functor_arity], false).
conformance_query(make_term, 'mkt_ok/1', [take], true).
conformance_query(make_term, 'mkt_ok/1', [take_name], false).
conformance_query(make_term, 'mkt_ok/1', [take_functor], true).
conformance_query(make_term, 'mkt_ok/1', [take_functor_arity], false).
conformance_query(make_term, 'mkt_ok/1', [round_univ], true).
conformance_query(make_term, 'mkt_ok/1', [round_functor], true).
conformance_query(make_term, 'mkt_ok/1', [later_arg], true).
conformance_query(make_term, 'mkt_ok/1', [later_term], true).
conformance_query(make_term, 'mkt_ok/1', [later_call], true).
conformance_query(make_term, 'mkt_ok/1', [later_take], true).
conformance_query(make_term, 'mkt_ok/1', [later_functor], true).
conformance_query(make_term, 'mkt_ok/1', [next_clause], true).
conformance_query(make_term, 'mkt_ok/1', [next_name], true).
conformance_query(make_term, 'mkt_ok/1', [next_none], false).
conformance_query(make_term, 'mkt_ok/1', [bound_arg], false).
conformance_query(make_term, 'mkt_ok/1', [number], true).
conformance_query(make_term, 'mkt_ok/1', [list_term], true).
conformance_query(make_term, 'mkt_ok/1', [alias], true).
conformance_query(make_term, 'mkt_ok/1', [alias_call], true).
conformance_query(make_term, 'mkt_ok/1', [alias_inside], true).
conformance_query(make_term, 'mkt_ok/1', [alias_name], false).
conformance_query(make_term, 'mkt_ok/1', [open_list], false).
conformance_query(make_term, 'mkt_ok/1', [open_name], false).
conformance_query(make_term, 'mkt_ok/1', [term_name], false).
conformance_query(make_term, 'mkt_ok/1', [open_only], false).
conformance_query(make_term, 'mkt_ok/1', [term_only], false).
conformance_query(make_term, 'mkt_ok/1', [number_name], false).
conformance_query(make_term, 'mkt_ok/1', [open_zero], false).
conformance_query(make_term, 'mkt_ok/1', [term_zero], false).
conformance_query(make_term, 'mkt_ok/1', [open_arity], false).

% ---- the name of a term is an atom -------------------------------------------
% The name that =../2 and functor/3 take from a term is the atom of that name,
% also when the name holds a slash, looks like a number or is an operator, and
% a term built from an atom is the term in the source: to is/2, as a goal and in
% the standard order.
:- dynamic user:tnm_ok/1, user:tnm_name/1, user:tnm_part/1, user:tnm_set/1.

user:tnm_name(+).
user:tnm_name(//).
user:tnm_part(b).
user:tnm_part('a!').
user:tnm_part(a).
user:tnm_set(L) :- aggregate_all(set(T), (user:tnm_part(N), T =.. [N, 1]), L).
user:tnm_ok(sum) :- user:tnm_name(N), T =.. [N, 7, 2], X is T, X =:= 9.
user:tnm_ok(quotient) :- user:tnm_name(N), T =.. [N, 7, 2], X is T, X =:= 3.
user:tnm_ok(divide) :- var(T), N = (/), functor(T, N, 2), T = 8 / 2, X is T, X =:= 4.
user:tnm_ok(divide_name) :- T = 8 / 2, functor(T, N, _), N == (/).
user:tnm_ok(slash) :- T = 'a/1'(x), functor(T, N, A), N == 'a/1', A =:= 1.
user:tnm_ok(slash_part) :- T = 'a/1'(x), T =.. [a, _].
user:tnm_ok(slash_whole) :- T = a(x), T =.. ['a/1', _].
user:tnm_ok(digit) :- T = '5'(x), T =.. [N, _], N == '5'.
user:tnm_ok(digit_number) :- T = '5'(x), T =.. [N, _], N == 5.
user:tnm_ok(arity) :- T = g(1), functor(T, N, _), U =.. [N, 1, 2], U = g(_, B), B =:= 2.
user:tnm_ok(arity_other) :- T = g(1), functor(T, N, _), U =.. [N, 1, 2], T = U.
user:tnm_ok(atom_same) :- T = g(1), functor(T, N, _), T == N.
user:tnm_ok(part_term) :- T = g(1, h(2)), T =.. [_, _, U], functor(U, N, _), N == h.
user:tnm_ok(known_list) :- T = g(1, 2), L = [g, 1, 2], T =.. L.
user:tnm_ok(known_list_other) :- T = g(1, 2), L = [g, 1, 3], T =.. L.
user:tnm_ok(rest) :- R = [1, 2], L = [g|R], T =.. L, T = g(_, B), B =:= 2.
user:tnm_ok(order) :- user:tnm_set(L), L = [A, B, _], A = a(_), B = 'a!'(_).
user:tnm_ok(order_wrong) :- user:tnm_set(L), L = [A|_], A = 'a!'(_).
user:tnm_ok(list_name) :- T = [1, 2], functor(T, N, _), N == '[|]'.
user:tnm_ok(list_dot) :- T = [1, 2], T =.. ['.'|_].
user:tnm_ok(list_make) :- var(T), N = '[|]', T =.. [N, 1, []], T = [A], A =:= 1.
user:tnm_ok(list_make_dot) :- var(T), N = '.', T =.. [N, 1, []], T = [_].

conformance_program(term_names, [user:tnm_name/1, user:tnm_part/1, user:tnm_set/1, user:tnm_ok/1]).
conformance_query(term_names, 'tnm_ok/1', [sum], true).
conformance_query(term_names, 'tnm_ok/1', [quotient], true).
conformance_query(term_names, 'tnm_ok/1', [divide], true).
conformance_query(term_names, 'tnm_ok/1', [divide_name], true).
conformance_query(term_names, 'tnm_ok/1', [slash], true).
conformance_query(term_names, 'tnm_ok/1', [slash_part], false).
conformance_query(term_names, 'tnm_ok/1', [slash_whole], false).
conformance_query(term_names, 'tnm_ok/1', [digit], true).
conformance_query(term_names, 'tnm_ok/1', [digit_number], false).
conformance_query(term_names, 'tnm_ok/1', [arity], true).
conformance_query(term_names, 'tnm_ok/1', [arity_other], false).
conformance_query(term_names, 'tnm_ok/1', [atom_same], false).
conformance_query(term_names, 'tnm_ok/1', [part_term], true).
conformance_query(term_names, 'tnm_ok/1', [known_list], true).
conformance_query(term_names, 'tnm_ok/1', [known_list_other], false).
conformance_query(term_names, 'tnm_ok/1', [rest], true).
conformance_query(term_names, 'tnm_ok/1', [order], true).
conformance_query(term_names, 'tnm_ok/1', [order_wrong], false).
conformance_query(term_names, 'tnm_ok/1', [list_name], true).
conformance_query(term_names, 'tnm_ok/1', [list_dot], false).
conformance_query(term_names, 'tnm_ok/1', [list_make], true).
conformance_query(term_names, 'tnm_ok/1', [list_make_dot], false).

% name_goal: a goal and a recovery of catch/3 that are terms find their clauses
% by name and arity.
:- dynamic user:tng_is/1, user:tng_is/2, user:tng_throw/1, user:tng_ok/1.

user:tng_is(1).
user:tng_is(2, 3).
user:tng_throw(X) :- throw(oops(X)).
user:tng_ok(caught) :- G = tng_throw(4), catch(G, oops(X), true), X =:= 4.
user:tng_ok(goal_true) :- G = tng_is(2, 3), catch(G, _, true).
user:tng_ok(goal_false) :- G = tng_is(3, 3), catch(G, _, true).
user:tng_ok(recovery) :- G = tng_throw(4), R = tng_is(1), catch(G, oops(_), R).
user:tng_ok(recovery_false) :- G = tng_throw(4), R = tng_is(7), catch(G, oops(_), R).

conformance_program(name_goal, [user:tng_is/1, user:tng_is/2, user:tng_throw/1, user:tng_ok/1]).
conformance_query(name_goal, 'tng_ok/1', [caught], true).
conformance_query(name_goal, 'tng_ok/1', [goal_true], true).
conformance_query(name_goal, 'tng_ok/1', [goal_false], false).
conformance_query(name_goal, 'tng_ok/1', [recovery], true).
conformance_query(name_goal, 'tng_ok/1', [recovery_false], false).

% ---- a result that is the argument itself ------------------------------------
% arg(1, g(X), X) and its like leave X unbound, whatever name X has there, and a
% later binding reaches the term.
:- dynamic user:sva_n/1, user:sva_ok/1.

user:sva_n(1).
user:sva_n(2).
user:sva_ok(var) :- T = g(X), user:sva_n(I), arg(I, T, X), X = 5, T = g(Y), Y =:= 5.
user:sva_ok(literal) :- T = g(X), arg(1, T, X), X = 5, T = g(Y), Y =:= 5.
user:sva_ok(alias) :- T = g(X), X = Z, user:sva_n(I), arg(I, T, Z), Z = 5, T = g(Y), Y =:= 5.
user:sva_ok(alias_literal) :- T = g(X), X = Z, arg(1, T, Z), Z = 5, X =:= 5.
user:sva_ok(alias_first) :- Z = X, T = g(X), user:sva_n(I), arg(I, T, Z), X = 5, Z =:= 5.
user:sva_ok(redo) :- T = g(X, W), user:sva_n(I), arg(I, T, W), I = 2, X = 1, W = 7, T = g(A, B), A =:= 1, B =:= 7.
user:sva_ok(both) :- T = g(X, X), user:sva_n(I), arg(I, T, X), I = 2, X = 1.
user:sva_ok(free) :- T = g(X), user:sva_n(I), arg(I, T, X), var(X).
user:sva_ok(univ) :- T = g(X), T =.. [N, X], N == g, var(X), X = 1, T = g(Y), Y =:= 1.
user:sva_ok(univ_list) :- T = g(X), L = [g, X], T =.. L, X = 1, L = [_, Y], Y =:= 1.
user:sva_ok(copy) :- T = g(X), copy_term(T, T), var(X).
user:sva_ok(functor) :- functor(T, g, 1), arg(1, T, X), arg(1, T, X), X = 2, T = g(Y), Y =:= 2.
user:sva_ok(bound) :- T = g(X, W), user:sva_n(I), arg(I, T, W), I = 1, X = 1, W = 2.

conformance_program(same_variable, [user:sva_n/1, user:sva_ok/1]).
conformance_query(same_variable, 'sva_ok/1', [var], true).
conformance_query(same_variable, 'sva_ok/1', [literal], true).
conformance_query(same_variable, 'sva_ok/1', [alias], true).
conformance_query(same_variable, 'sva_ok/1', [alias_literal], true).
conformance_query(same_variable, 'sva_ok/1', [alias_first], true).
conformance_query(same_variable, 'sva_ok/1', [redo], true).
conformance_query(same_variable, 'sva_ok/1', [both], true).
conformance_query(same_variable, 'sva_ok/1', [free], true).
conformance_query(same_variable, 'sva_ok/1', [univ], true).
conformance_query(same_variable, 'sva_ok/1', [univ_list], true).
conformance_query(same_variable, 'sva_ok/1', [copy], true).
conformance_query(same_variable, 'sva_ok/1', [functor], true).
conformance_query(same_variable, 'sva_ok/1', [bound], false).

% ---- a term in a clause head, and an unbound argument ------------------------
% The caller has the term, its variables are those of the clause, and an answer
% that an aggregate collects or an exception carries keeps what is inside it.
:- dynamic user:hda_c/1, user:hda_free/1, user:hda_two/2, user:hda_nest/1, user:hda_lst/1, user:hda_lst2/1,
    user:hda_sh/1, user:hda_app/3, user:hda_rev/3, user:hda_pair/1, user:hda_mk/2,
    user:hda_inner/2, user:hda_three/1, user:hda_thr/1, user:hda_chk/2, user:hda_part/1,
    user:hda_emp/1, user:hda_tree/2, user:hda_dbl/2, user:hda_ok/1, user:hdc_ok/1.

user:hda_c(g(1)).
user:hda_two(f(X, b), X).
user:hda_nest(a(b(C, d(C)), [C, e|_])).
user:hda_lst([1, 2, 3]).
user:hda_lst2([X, X|T]) :- T = [z].
user:hda_sh(p(f(W), W)).
user:hda_app([], L, L).
user:hda_app([H|T], L, [H|R]) :- user:hda_app(T, L, R).
user:hda_rev([], A, A).
user:hda_rev([H|T], A, R) :- user:hda_rev(T, [H|A], R).
user:hda_pair(k(1, one)).
user:hda_pair(k(2, two)).
user:hda_pair(k(3, three)).
user:hda_mk(N, s(M)) :- N > 0, K is N - 1, user:hda_mk(K, M).
user:hda_mk(0, z).
user:hda_inner([a(X)|T], X) :- T = [].
user:hda_three(t(_)).
user:hda_three(t(1)).
user:hda_three(u(_, _)).
user:hda_free(f(_, c)).
user:hda_free(f(_, b)).
user:hda_free(f(_, a)).
user:hda_thr(e(X)) :- X = 1, throw(e(X)).
user:hda_chk(g(X), X).
user:hda_part(q(_, 2)).
user:hda_emp([]).
user:hda_tree(L, n(l(L), l(L))).
user:hda_dbl([], []).
user:hda_dbl([X|Xs], [Y|Ys]) :- Y is X * 2, user:hda_dbl(Xs, Ys).

user:hda_ok(two) :- user:hda_two(Y, a), Y = f(A, B), A == a, B == b.
user:hda_ok(two2) :- user:hda_two(Y, X), X = 7, Y == f(7, b).
user:hda_ok(nest) :- user:hda_nest(T), T = a(b(X, d(Y)), [Z, E|R]), X == Y, Y == Z, E == e, var(R), X = 1, Z == 1.
user:hda_ok(nest_no) :- user:hda_nest(a(b(1, d(2)), _)).
user:hda_ok(lst) :- user:hda_lst(L), L == [1, 2, 3].
user:hda_ok(lst_len) :- user:hda_lst(L), length(L, N), N =:= 3.
user:hda_ok(lst_len_no) :- user:hda_lst(L), length(L, 2).
user:hda_ok(lst2) :- user:hda_lst2(L), L = [A, B, C], A = 5, B == 5, C == z.
user:hda_ok(sh) :- user:hda_sh(p(F, W)), W = 3, F == f(3).
user:hda_ok(app) :- user:hda_app([1, 2], [3], L), L == [1, 2, 3].
user:hda_ok(app_split) :- user:hda_app(X, [3], [1, 2, 3]), X == [1, 2].
user:hda_ok(app_open) :- user:hda_app(X, _, L), X = [_, _], L = [P, Q|_], P = 1, Q = 2, X == [1, 2].
user:hda_ok(rev) :- user:hda_rev([1, 2, 3], [], L), L == [3, 2, 1].
user:hda_ok(mk) :- user:hda_mk(3, T), T == s(s(s(z))).
user:hda_ok(inner) :- user:hda_inner(L, X), X = 4, L == [a(4)].
user:hda_ok(chk) :- user:hda_chk(T, 3), T == g(3).
user:hda_ok(chk2) :- T = h(U), user:hda_chk(U, V), V = 2, T == h(g(2)).
user:hda_ok(part2) :- X = q(A, B), user:hda_part(X), B == 2, var(A), A = 1, X == q(1, 2).
user:hda_ok(undo) :- ( user:hda_c(T), T = g(2) ; T = none ), T == none.
user:hda_ok(undo2) :- ( \+ (user:hda_c(T), T == g(1)) -> fail ; var(T) ).
user:hda_ok(emp) :- user:hda_emp(L), L == [].
user:hda_ok(tree) :- user:hda_tree(L, T), L = x, T == n(l(x), l(x)).
user:hda_ok(copy) :- user:hda_c(T), copy_term(T, U), U == g(1).
user:hda_ok(univ) :- user:hda_c(T), T =.. L, L == [g, 1].
user:hda_ok(arith) :- user:hda_sh(p(f(2), W)), X is W + 1, X =:= 3.
user:hda_ok(dbl_twice) :- user:hda_dbl([1, 2], L), user:hda_dbl(L, M), M == [4, 8].

user:hdc_ok(pair_redo) :- user:hda_pair(K), K = k(3, X), X == three.
user:hdc_ok(diff) :- user:hda_three(A), user:hda_three(B), A = t(X), B = t(Y), X \== Y, A \== B.
user:hdc_ok(pair_all) :- findall(K, user:hda_pair(K), L), L == [k(1, one), k(2, two), k(3, three)].
user:hdc_ok(pair_count) :- aggregate_all(count, user:hda_pair(_), N), N =:= 3.
user:hdc_ok(pair_set) :- aggregate_all(set(K), user:hda_pair(K), L), L == [k(1, one), k(2, two), k(3, three)].
user:hdc_ok(pair_sum) :- aggregate_all(sum(N), user:hda_pair(k(N, _)), S), S =:= 6.
user:hdc_ok(three) :- findall(T, user:hda_three(T), L), L = [t(A), t(B), u(C, D)], var(A), B == 1, C \== D, A = 1, var(C).
user:hdc_ok(thr) :- catch(hda_thr(_), E, true), E == e(1).
% Three answers that differ in a new variable first: which comes first is up to
% the system (tests/test_wam_clause_cut_answers.pl has the order for Haskell).
user:hdc_ok(set_new) :- aggregate_all(set(T), user:hda_free(T), L), L = [f(_, A), f(_, B), f(_, C)],
    A \== B, B \== C, A \== C.
user:hdc_ok(twin) :- findall(X-X, user:hda_free(_), L), L = [A-B, C-D, _], A == B, C == D, A \== C.
user:hdc_ok(nested) :- findall(T-L1, ( user:hda_three(T), findall(T-Y, user:hda_free(f(Y, _)), L1) ), L),
    L = [t(A)-[t(B)-C, t(D)-_, _], _, _], var(A), B \== D, B \== C.

conformance_program(head_answers, [user:hda_c/1, user:hda_two/2, user:hda_nest/1, user:hda_lst/1,
    user:hda_lst2/1, user:hda_sh/1, user:hda_app/3, user:hda_rev/3,
    user:hda_mk/2, user:hda_inner/2, user:hda_chk/2, user:hda_part/1,
    user:hda_emp/1, user:hda_tree/2, user:hda_dbl/2, user:hda_ok/1]).
conformance_query(head_answers, 'hda_ok/1', [two], true).
conformance_query(head_answers, 'hda_ok/1', [two2], true).
conformance_query(head_answers, 'hda_ok/1', [nest], true).
conformance_query(head_answers, 'hda_ok/1', [nest_no], false).
conformance_query(head_answers, 'hda_ok/1', [lst], true).
conformance_query(head_answers, 'hda_ok/1', [lst_len], true).
conformance_query(head_answers, 'hda_ok/1', [lst_len_no], false).
conformance_query(head_answers, 'hda_ok/1', [lst2], true).
conformance_query(head_answers, 'hda_ok/1', [sh], true).
conformance_query(head_answers, 'hda_ok/1', [app], true).
conformance_query(head_answers, 'hda_ok/1', [app_split], true).
conformance_query(head_answers, 'hda_ok/1', [app_open], true).
conformance_query(head_answers, 'hda_ok/1', [rev], true).
conformance_query(head_answers, 'hda_ok/1', [mk], true).
conformance_query(head_answers, 'hda_ok/1', [inner], true).
conformance_query(head_answers, 'hda_ok/1', [chk], true).
conformance_query(head_answers, 'hda_ok/1', [chk2], true).
conformance_query(head_answers, 'hda_ok/1', [part2], true).
conformance_query(head_answers, 'hda_ok/1', [undo], true).
conformance_query(head_answers, 'hda_ok/1', [undo2], true).
conformance_query(head_answers, 'hda_ok/1', [emp], true).
conformance_query(head_answers, 'hda_ok/1', [tree], true).
conformance_query(head_answers, 'hda_ok/1', [copy], true).
conformance_query(head_answers, 'hda_ok/1', [univ], true).
conformance_query(head_answers, 'hda_ok/1', [arith], true).
conformance_query(head_answers, 'hda_ok/1', [dbl_twice], true).
conformance_program(head_collect, [user:hda_pair/1, user:hda_free/1, user:hda_three/1, user:hda_thr/1,
    user:hdc_ok/1]).
conformance_query(head_collect, 'hdc_ok/1', [pair_redo], true).
conformance_query(head_collect, 'hdc_ok/1', [diff], true).
conformance_query(head_collect, 'hdc_ok/1', [pair_all], true).
conformance_query(head_collect, 'hdc_ok/1', [pair_count], true).
conformance_query(head_collect, 'hdc_ok/1', [pair_set], true).
conformance_query(head_collect, 'hdc_ok/1', [pair_sum], true).
conformance_query(head_collect, 'hdc_ok/1', [three], true).
conformance_query(head_collect, 'hdc_ok/1', [thr], true).
conformance_query(head_collect, 'hdc_ok/1', [set_new], true).
conformance_query(head_collect, 'hdc_ok/1', [twin], true).
conformance_query(head_collect, 'hdc_ok/1', [nested], true).

% ---- member/2 on a list that a clause head, findall/3 or the query made ------
:- dynamic user:hdl_p/1, user:hdl_q/1, user:hdl_o/1, user:hdl_i/1, user:hdl_ok/1.

user:hdl_p([a, b]).
user:hdl_q([g(1), g(2), g(3)]).
user:hdl_o([a|_]).
user:hdl_i(a).
user:hdl_i(b).
user:hdl_ok(first) :- user:hdl_p(L), member(a, L).
user:hdl_ok(second) :- user:hdl_p(L), member(b, L).
user:hdl_ok(miss) :- user:hdl_p(L), member(z, L).
user:hdl_ok(not_first) :- user:hdl_p(L), \+ member(a, L).
user:hdl_ok(not_second) :- user:hdl_p(L), \+ member(b, L).
user:hdl_ok(not_miss) :- user:hdl_p(L), \+ member(z, L).
user:hdl_ok(term) :- user:hdl_q(L), member(g(2), L).
user:hdl_ok(not_term) :- user:hdl_q(L), \+ member(g(3), L).
user:hdl_ok(not_term_miss) :- user:hdl_q(L), \+ member(g(4), L).
user:hdl_ok(made) :- findall(X, user:hdl_i(X), L), member(b, L).
user:hdl_ok(not_made) :- findall(X, user:hdl_i(X), L), \+ member(b, L).
user:hdl_ok(not_made_miss) :- findall(X, user:hdl_i(X), L), \+ member(z, L).
user:hdl_ok(open) :- user:hdl_o(L), member(z, L), L = [_, Z|_], Z == z.
user:hdl_ok(not_open) :- user:hdl_o(L), \+ member(z, L).
user:hdl_ok(next) :- user:hdl_p(L), member(X, L), X == b.

conformance_program(head_lists, [user:hdl_p/1, user:hdl_q/1, user:hdl_o/1, user:hdl_i/1, user:hdl_ok/1]).
conformance_query(head_lists, 'hdl_ok/1', [first], true).
conformance_query(head_lists, 'hdl_ok/1', [second], true).
conformance_query(head_lists, 'hdl_ok/1', [miss], false).
conformance_query(head_lists, 'hdl_ok/1', [not_first], false).
conformance_query(head_lists, 'hdl_ok/1', [not_second], false).
conformance_query(head_lists, 'hdl_ok/1', [not_miss], true).
conformance_query(head_lists, 'hdl_ok/1', [term], true).
conformance_query(head_lists, 'hdl_ok/1', [not_term], false).
conformance_query(head_lists, 'hdl_ok/1', [not_term_miss], true).
conformance_query(head_lists, 'hdl_ok/1', [made], true).
conformance_query(head_lists, 'hdl_ok/1', [not_made], false).
conformance_query(head_lists, 'hdl_ok/1', [not_made_miss], true).
conformance_query(head_lists, 'hdl_ok/1', [open], true).
conformance_query(head_lists, 'hdl_ok/1', [not_open], false).
conformance_query(head_lists, 'hdl_ok/1', [next], true).

% ---- the goal of catch/3 fails, or has another answer ------------------------
% The clause then goes back into its own earlier goals, once for each answer.
:- dynamic user:cgo_p/1, user:cgo_big/1, user:cgo_g/2, user:cgo_no/0, user:cgo_two/0,
    user:cgo_throw/1, user:cgo_ok/1.

user:cgo_p(1).
user:cgo_p(2).
user:cgo_p(3).
user:cgo_big(X) :- X > 5.
user:cgo_g(1, cgo_p(1)).
user:cgo_g(2, cgo_p(7)).
user:cgo_g(3, cgo_p(3)).
user:cgo_no :- fail.
user:cgo_two :- user:cgo_p(X), X > 1.
user:cgo_throw(X) :- X > 1, throw(big(X)).
user:cgo_ok(fail_all) :- findall(X, ( user:cgo_p(X), catch(cgo_big(X), _, true) ), L), L == [].
user:cgo_ok(some) :- findall(X, ( user:cgo_g(X, G), catch(G, _, true) ), L), L == [1, 3].
user:cgo_ok(no_args) :- findall(X, ( user:cgo_p(X), catch(cgo_no, _, true) ), L), L == [].
user:cgo_ok(caught) :- findall(X-B, ( user:cgo_p(X), catch(cgo_throw(X), big(B), true) ), L), L == [2-2, 3-3].
user:cgo_ok(after_fail) :- user:cgo_p(X), G = cgo_big(X), catch(G, _, true).
user:cgo_ok(next) :- user:cgo_p(X), catch(cgo_p(X), _, fail), X = 2.
user:cgo_ok(first) :- catch(cgo_p(X), _, true), X == 1.
% Every answer of the goal, and what a target that keeps the first one gives.
user:cgo_ok(every) :- findall(Y, ( catch(cgo_two, _, true), user:cgo_p(Y) ), L), L == [1, 2, 3, 1, 2, 3].
user:cgo_ok(only_first) :- findall(Y, ( catch(cgo_two, _, true), user:cgo_p(Y) ), L), L == [1, 2, 3].
user:cgo_ok(go_on) :- findall(X-Y, ( catch(cgo_p(X), _, true), X > 1, user:cgo_p(Y), Y > 2 ), L), L == [2-3, 3-3].
user:cgo_ok(go_on_none) :- findall(X-Y, ( catch(cgo_p(X), _, true), X > 1, user:cgo_p(Y), Y > 2 ), L), L == [].
user:cgo_ok(redo) :- catch(cgo_p(X), _, true), X = 3.
user:cgo_ok(two_then_fail) :- catch(cgo_two, _, true), fail.
user:cgo_ok(two_then_none) :- catch(cgo_two, _, true), user:cgo_p(X), X > 5.
user:cgo_ok(recovery_fail) :- user:cgo_p(X), X > 1, catch(cgo_throw(X), big(_), cgo_big(X)).

conformance_program(catch_goal, [user:cgo_p/1, user:cgo_big/1, user:cgo_g/2, user:cgo_no/0, user:cgo_two/0,
    user:cgo_throw/1, user:cgo_ok/1]).
conformance_query(catch_goal, 'cgo_ok/1', [fail_all], true).
conformance_query(catch_goal, 'cgo_ok/1', [some], true).
conformance_query(catch_goal, 'cgo_ok/1', [no_args], true).
conformance_query(catch_goal, 'cgo_ok/1', [caught], true).
conformance_query(catch_goal, 'cgo_ok/1', [after_fail], false).
conformance_query(catch_goal, 'cgo_ok/1', [next], true).
conformance_query(catch_goal, 'cgo_ok/1', [first], true).
conformance_query(catch_goal, 'cgo_ok/1', [redo], true).
conformance_query(catch_goal, 'cgo_ok/1', [every], true).
conformance_query(catch_goal, 'cgo_ok/1', [only_first], false).
conformance_query(catch_goal, 'cgo_ok/1', [go_on], true).
conformance_query(catch_goal, 'cgo_ok/1', [go_on_none], false).
conformance_query(catch_goal, 'cgo_ok/1', [two_then_fail], false).
conformance_query(catch_goal, 'cgo_ok/1', [two_then_none], false).
conformance_query(catch_goal, 'cgo_ok/1', [recovery_fail], false).

% Programs whose every query runs, also under CONFORMANCE_SAMPLE: each query
% is a shape of its own, and an `all` query can hide one that is wrong.
conformance_unsampled(arg_live).
conformance_unsampled(build_term).
conformance_unsampled(build_answers).
conformance_unsampled(findall_live).
conformance_unsampled(findall_live_new).
conformance_unsampled(findall_live_sum).
conformance_unsampled(findall_result).
conformance_unsampled(findall_partly).
conformance_unsampled(findall_fixed).
conformance_unsampled(bagof_fixed).
conformance_unsampled(sum_result).
conformance_unsampled(findall_after).
conformance_unsampled(findall_nested).
conformance_unsampled(count_after).
conformance_unsampled(findall_term).
conformance_unsampled(count_term).
conformance_unsampled(bagof_term).
conformance_unsampled(agg_inner).
conformance_unsampled(agg_expr).
conformance_unsampled(agg_num).
conformance_unsampled(agg_big).
conformance_unsampled(bagof_sum).
conformance_unsampled(bagof_result).
conformance_unsampled(make_term).
conformance_unsampled(term_names).
conformance_unsampled(name_goal).
conformance_unsampled(same_variable).
conformance_unsampled(head_answers).
conformance_unsampled(head_collect).
conformance_unsampled(head_lists).
conformance_unsampled(catch_goal).
conformance_unsampled(bagof_inner).

% ============================================================
% W3 join / nested-cut regressions (Rattle W3 / #4593)
%
% OPT-IN ONLY. Registered as w3_diagnostic_program/2 +
% w3_diagnostic_query/4 — NOT as conformance_program/2 — so default
% local runs and CI CONFORMANCE_PROGRAMS lists never pick them up.
% Green CI alone is NOT evidence that W3 passes. Run via:
%   swipl -q -f init.pl -s tests/test_wam_w3_join_cut_regression.pl \
%         -g "run_w3_join_cut_matrix, halt."
%
% Shared compiler bugs Rattle works around in normal_body/3. Fixtures
% compile the UNFIXED source shapes.
%
% Query kinds:
%   * Existence-only (*_ok/1): unbound output, then ==/2 on the binding.
%     Independent of findall — a collection bug cannot disguise a cut bug.
%   * Enumeration (*_enum_ok/1): findall(Template, Goal, Actual) with a
%     FRESH Actual, then Actual == Expected (identity, not unification
%     into a bound third argument — that path is broken in the shared
%     compiler). Negative controls (*_enum_neg/1) expect false.
%   * Cut-free findall control: verifies collection + post-check without
%     any cut interaction.
%
% Programs:
%   w3_join_bind   — Bug 1 existence-only
%   w3_cut_bind    — Bug 2 first-binding only (no findall)
%   w3_findall_ctrl — cut-free findall positive + negative
%   w3_cut_enum    — Bug 2 ordered answers + negatives + probe/1
%   w3_cut_edge    — then/else cuts, nested cond, negation, duplicates,
%                    untaken branches, vars first seen in negation
% ============================================================

w3_diagnostic_programs([
    w3_join_bind,
    w3_cut_bind,
    w3_findall_ctrl,
    w3_cut_enum,
    w3_cut_edge
]).

% --- Bug 1 subjects ---
:- dynamic user:w3jc_else_only/2, user:w3jc_then_only/2, user:w3jc_disj/1.
:- dynamic user:w3jc_neg_join/2, user:w3jc_alias/2, user:w3jc_nested/2.
:- dynamic user:w3jc_id/2, user:w3jc_live/2.
:- dynamic user:w3jc_else_only_ok/1, user:w3jc_then_only_ok/1, user:w3jc_disj_ok/1.
:- dynamic user:w3jc_neg_join_ok/1, user:w3jc_alias_ok/1, user:w3jc_nested_ok/1.
:- dynamic user:w3jc_live_ok/1.

user:w3jc_else_only(X, Y) :- (X > 1 -> true ; Z = 1), Y = f(Z).
user:w3jc_else_only_ok(ok) :- once(user:w3jc_else_only(0, Y)), Y == f(1).

user:w3jc_then_only(X, Y) :- (X > 1 -> Z = X ; true), Y = f(Z, Z).
user:w3jc_then_only_ok(ok) :- once(user:w3jc_then_only(2, Y)), Y == f(2, 2).

user:w3jc_disj(Y) :- (fail ; Z = 1), Y = f(Z).
user:w3jc_disj_ok(ok) :- once(user:w3jc_disj(Y)), Y == f(1).

user:w3jc_neg_join(X, Y) :-
    \+ (X = 99),
    ( X > 1 -> true ; Z = 1 ),
    Y = f(Z).
user:w3jc_neg_join_ok(ok) :- once(user:w3jc_neg_join(0, Y)), Y == f(1).

user:w3jc_alias(X, Y) :- (X > 1 -> A = Z ; Z = 1, A = Z), Y = f(Z, A).
user:w3jc_alias_ok(ok) :- once(user:w3jc_alias(0, Y)), Y == f(1, 1).

user:w3jc_nested(X, R) :-
    ( X > 1, ( X > 2 -> A = big ; B = mid ), R0 = [A, B]
    ; R0 = [B]
    ),
    R = r(B, R0).
user:w3jc_nested_ok(ok) :-
    once(( user:w3jc_nested(2, R),
           R = r(B, [A, B]),
           B == mid,
           var(A)
         )).

user:w3jc_id(X, X).
user:w3jc_live(X, Y) :- (X > 1 -> true ; Z = 1), user:w3jc_id(Z, W), Y = f(W).
user:w3jc_live_ok(ok) :- once(user:w3jc_live(0, Y)), Y == f(1).

% --- Bug 2 subjects (first-binding independent of findall) ---
:- dynamic user:w3jc_q/2, user:w3jc_pick/1, user:w3jc_caller/2.
:- dynamic user:w3jc_cond_fail/2, user:w3jc_ord/2.
:- dynamic user:w3jc_q_first_ok/1, user:w3jc_cond_fail_ok/1.
:- dynamic user:w3jc_ord_cut_ok/1, user:w3jc_ord_nocut_ok/1.

user:w3jc_q(X, Y) :- ((X = 1 ; X = 2, !) -> Y = a ; Y = b).
user:w3jc_q(_, c).

% First-binding (not mere existence): once/1 then ==/2, so a wrong early
% answer cannot be skipped by retry. Does NOT prove the next clause survived
% — that is w3jc_q_enum_ok/1's job.
user:w3jc_q_first_ok(ok) :- once(user:w3jc_q(2, Y)), Y == a.

user:w3jc_pick(1).
user:w3jc_pick(2).
user:w3jc_caller(X, Y) :- user:w3jc_pick(X), user:w3jc_q(2, Y).

user:w3jc_cond_fail(X, Y) :- ((X = 2, !, fail) -> Y = a ; Y = b).
user:w3jc_cond_fail_ok(ok) :- once(user:w3jc_cond_fail(2, Y)), Y == b.

user:w3jc_ord(X, Y) :- X = 1, !, Y = first.
user:w3jc_ord(_, second).
user:w3jc_ord_cut_ok(ok) :- once(user:w3jc_ord(1, Y)), Y == first.
user:w3jc_ord_nocut_ok(ok) :- once(user:w3jc_ord(2, Y)), Y == second.

% --- Cut-free findall control (no cuts; collection + == only) ---
:- dynamic user:w3jc_plain/1.
:- dynamic user:w3jc_findall_ctrl_ok/1, user:w3jc_findall_ctrl_neg/1.

user:w3jc_plain(a).
user:w3jc_plain(b).
user:w3jc_plain(a).   % duplicate — order and multiplicity must be kept
user:w3jc_findall_ctrl_ok(ok) :-
    findall(X, user:w3jc_plain(X), Actual),
    Actual == [a, b, a].
% Deliberately wrong expected list — wrapper must FAIL (query expects false).
user:w3jc_findall_ctrl_neg(ok) :-
    findall(X, user:w3jc_plain(X), Actual),
    Actual == [a, b].

% --- Enumeration with fresh Actual + == (not bound third arg) ---
:- dynamic user:w3jc_q_enum_ok/1, user:w3jc_q_enum_neg/1.
:- dynamic user:w3jc_caller_enum_ok/1, user:w3jc_caller_enum_neg/1.
:- dynamic user:w3jc_ord_enum_ok/1, user:w3jc_ord_enum_neg/1.
:- dynamic user:w3jc_probe/1.
:- dynamic user:w3jc_probe_enum_ok/1, user:w3jc_probe_enum_neg/1.
:- dynamic user:w3jc_probe_first_ok/1.

% Correct list after fresh collection.
user:w3jc_q_enum_ok(ok) :-
    findall(Y, user:w3jc_q(2, Y), Actual),
    Actual == [a, c].
% Wrong list must NOT match (negative control).
user:w3jc_q_enum_neg(ok) :-
    findall(Y, user:w3jc_q(2, Y), Actual),
    Actual == [a].

user:w3jc_caller_enum_ok(ok) :-
    findall(X-Y, user:w3jc_caller(X, Y), Actual),
    Actual == [1-a, 1-c, 2-a, 2-c].
user:w3jc_caller_enum_neg(ok) :-
    findall(X-Y, user:w3jc_caller(X, Y), Actual),
    Actual == [1-a, 2-a].

user:w3jc_ord_enum_ok(ok) :-
    findall(Y, user:w3jc_ord(1, Y), A1),
    findall(Y, user:w3jc_ord(2, Y), A2),
    A1 == [first],
    A2 == [second].
user:w3jc_ord_enum_neg(ok) :-
    findall(Y, user:w3jc_ord(1, Y), Actual),
    Actual == [first, second].

% Local-cut discriminator (Rattle W3 / Claude).
% Ignored cut wrongly selects then_branch; overly broad cut loses next_clause.
user:w3jc_probe(Y) :- (((!, fail) ; true) -> Y = then_branch ; Y = else_branch).
user:w3jc_probe(next_clause).
user:w3jc_probe_first_ok(ok) :- once(user:w3jc_probe(Y)), Y == else_branch.
user:w3jc_probe_enum_ok(ok) :-
    findall(Y, user:w3jc_probe(Y), Actual),
    Actual == [else_branch, next_clause].
user:w3jc_probe_enum_neg(ok) :-
    findall(Y, user:w3jc_probe(Y), Actual),
    Actual == [then_branch, next_clause].

% --- Edge cases: then/else cuts, nested cond, negation, duplicates,
%     untaken branches, vars first seen inside negation ---
:- dynamic user:w3jc_cut_then/2, user:w3jc_cut_else/2.
:- dynamic user:w3jc_nest_cond/2.
:- dynamic user:w3jc_dup/1, user:w3jc_untaken/2, user:w3jc_neg_var/2.
:- dynamic user:w3jc_cut_then_ok/1, user:w3jc_cut_else_ok/1.
:- dynamic user:w3jc_nest_cond_ok/1, user:w3jc_neg_cut_ok/1.
:- dynamic user:w3jc_dup_enum_ok/1, user:w3jc_dup_enum_neg/1.
:- dynamic user:w3jc_untaken_ok/1, user:w3jc_neg_var_ok/1.
:- dynamic user:w3jc_cut_then_enum_ok/1, user:w3jc_cut_else_enum_ok/1.

% Cut in the then branch: condition succeeds, cut commits then, next clause gone.
user:w3jc_cut_then(X, Y) :- (X = 1 -> !, Y = then_cut ; Y = else_arm).
user:w3jc_cut_then(_, after).
user:w3jc_cut_then_ok(ok) :- once(user:w3jc_cut_then(1, Y)), Y == then_cut.
user:w3jc_cut_then_enum_ok(ok) :-
    findall(Y, user:w3jc_cut_then(1, Y), Actual),
    Actual == [then_cut].

% Cut in the else branch after a failing condition.
user:w3jc_cut_else(X, Y) :- (X = 1 -> Y = then_arm ; !, Y = else_cut).
user:w3jc_cut_else(_, after).
user:w3jc_cut_else_ok(ok) :- once(user:w3jc_cut_else(0, Y)), Y == else_cut.
user:w3jc_cut_else_enum_ok(ok) :-
    findall(Y, user:w3jc_cut_else(0, Y), Actual),
    Actual == [else_cut].

% Nested conditions with an inner cut.
user:w3jc_nest_cond(X, Y) :-
    ( ( X = 2 -> ! ; X = 1 ) -> Y = inner ; Y = outer_else ).
user:w3jc_nest_cond(_, next).
user:w3jc_nest_cond_ok(ok) :-
    findall(Y, user:w3jc_nest_cond(2, Y), Actual),
    Actual == [inner, next].

% Local-cut discriminator inside negation (Dot round-1).
% `\+ ((!, fail) ; true)` succeeds in SWI: the cut prunes the `;` alternative
% inside the negated goal, the conjunction fails, and negation succeeds.
% The cut must NOT prune a caller choice point or a later clause.
% (The old `w3jc_neg_cut(2)` form never reached a cut when X \= 1.)
:- dynamic user:w3jc_neg_cut_disc/0.
:- dynamic user:w3jc_neg_cut_caller_ok/1.
user:w3jc_neg_cut_disc :- \+ ((!, fail) ; true).
user:w3jc_neg_cut_ok(ok) :- user:w3jc_neg_cut_disc.
user:w3jc_neg_cut_caller_ok(ok) :-
    findall(X, (user:w3jc_pick(X), user:w3jc_neg_cut_disc), Actual),
    Actual == [1, 2].

% Duplicate answers: order and multiplicity preserved.
user:w3jc_dup(x).
user:w3jc_dup(y).
user:w3jc_dup(x).
user:w3jc_dup_enum_ok(ok) :-
    findall(A, user:w3jc_dup(A), Actual),
    Actual == [x, y, x].
user:w3jc_dup_enum_neg(ok) :-
    findall(A, user:w3jc_dup(A), Actual),
    Actual == [x, y].

% Untaken then-branch: else arm runs; then-local var must not leak.
user:w3jc_untaken(X, Y) :- (X > 5 -> Z = then_only ; Z = else_taken), Y = f(Z).
user:w3jc_untaken_ok(ok) :- once(user:w3jc_untaken(0, Y)), Y == f(else_taken).

% Variable first seen inside negation, then initialized on the else arm.
user:w3jc_neg_var(X, Y) :-
    \+ (X = 2, Z = 9),
    ( X > 1 -> true ; Z = 1 ),
    Y = f(Z).
user:w3jc_neg_var_ok(ok) :- once(user:w3jc_neg_var(0, Y)), Y == f(1).

% --- Opt-in diagnostic registry (NOT conformance_program/2) ---

w3_diagnostic_program(w3_join_bind, [
    user:w3jc_else_only/2, user:w3jc_else_only_ok/1,
    user:w3jc_then_only/2, user:w3jc_then_only_ok/1,
    user:w3jc_disj/1, user:w3jc_disj_ok/1,
    user:w3jc_neg_join/2, user:w3jc_neg_join_ok/1,
    user:w3jc_alias/2, user:w3jc_alias_ok/1,
    user:w3jc_nested/2, user:w3jc_nested_ok/1,
    user:w3jc_id/2, user:w3jc_live/2, user:w3jc_live_ok/1
]).
w3_diagnostic_program(w3_cut_bind, [
    user:w3jc_q/2, user:w3jc_q_first_ok/1,
    user:w3jc_cond_fail/2, user:w3jc_cond_fail_ok/1,
    user:w3jc_ord/2, user:w3jc_ord_cut_ok/1, user:w3jc_ord_nocut_ok/1,
    user:w3jc_probe/1, user:w3jc_probe_first_ok/1,
    user:w3jc_cut_then/2, user:w3jc_cut_then_ok/1,
    user:w3jc_cut_else/2, user:w3jc_cut_else_ok/1
]).
w3_diagnostic_program(w3_findall_ctrl, [
    user:w3jc_plain/1,
    user:w3jc_findall_ctrl_ok/1, user:w3jc_findall_ctrl_neg/1
]).
w3_diagnostic_program(w3_cut_enum, [
    user:w3jc_q/2, user:w3jc_q_enum_ok/1, user:w3jc_q_enum_neg/1,
    user:w3jc_pick/1, user:w3jc_caller/2,
    user:w3jc_caller_enum_ok/1, user:w3jc_caller_enum_neg/1,
    user:w3jc_ord/2, user:w3jc_ord_enum_ok/1, user:w3jc_ord_enum_neg/1,
    user:w3jc_probe/1, user:w3jc_probe_enum_ok/1, user:w3jc_probe_enum_neg/1
]).
w3_diagnostic_program(w3_cut_edge, [
    user:w3jc_cut_then/2, user:w3jc_cut_then_enum_ok/1,
    user:w3jc_cut_else/2, user:w3jc_cut_else_enum_ok/1,
    user:w3jc_nest_cond/2, user:w3jc_nest_cond_ok/1,
    user:w3jc_neg_cut_disc/0, user:w3jc_neg_cut_ok/1,
    user:w3jc_pick/1, user:w3jc_neg_cut_caller_ok/1,
    user:w3jc_dup/1, user:w3jc_dup_enum_ok/1, user:w3jc_dup_enum_neg/1,
    user:w3jc_untaken/2, user:w3jc_untaken_ok/1,
    user:w3jc_neg_var/2, user:w3jc_neg_var_ok/1
]).

w3_diagnostic_query(w3_join_bind, 'w3jc_else_only_ok/1', [ok], true).
w3_diagnostic_query(w3_join_bind, 'w3jc_then_only_ok/1', [ok], true).
w3_diagnostic_query(w3_join_bind, 'w3jc_disj_ok/1', [ok], true).
w3_diagnostic_query(w3_join_bind, 'w3jc_neg_join_ok/1', [ok], true).
w3_diagnostic_query(w3_join_bind, 'w3jc_alias_ok/1', [ok], true).
w3_diagnostic_query(w3_join_bind, 'w3jc_nested_ok/1', [ok], true).
w3_diagnostic_query(w3_join_bind, 'w3jc_live_ok/1', [ok], true).

w3_diagnostic_query(w3_cut_bind, 'w3jc_q_first_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_bind, 'w3jc_cond_fail_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_bind, 'w3jc_ord_cut_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_bind, 'w3jc_ord_nocut_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_bind, 'w3jc_probe_first_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_bind, 'w3jc_cut_then_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_bind, 'w3jc_cut_else_ok/1', [ok], true).

w3_diagnostic_query(w3_findall_ctrl, 'w3jc_findall_ctrl_ok/1', [ok], true).
w3_diagnostic_query(w3_findall_ctrl, 'w3jc_findall_ctrl_neg/1', [ok], false).

w3_diagnostic_query(w3_cut_enum, 'w3jc_q_enum_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_enum, 'w3jc_q_enum_neg/1', [ok], false).
w3_diagnostic_query(w3_cut_enum, 'w3jc_caller_enum_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_enum, 'w3jc_caller_enum_neg/1', [ok], false).
w3_diagnostic_query(w3_cut_enum, 'w3jc_ord_enum_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_enum, 'w3jc_ord_enum_neg/1', [ok], false).
w3_diagnostic_query(w3_cut_enum, 'w3jc_probe_enum_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_enum, 'w3jc_probe_enum_neg/1', [ok], false).

w3_diagnostic_query(w3_cut_edge, 'w3jc_cut_then_enum_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_edge, 'w3jc_cut_else_enum_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_edge, 'w3jc_nest_cond_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_edge, 'w3jc_neg_cut_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_edge, 'w3jc_neg_cut_caller_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_edge, 'w3jc_dup_enum_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_edge, 'w3jc_dup_enum_neg/1', [ok], false).
w3_diagnostic_query(w3_cut_edge, 'w3jc_untaken_ok/1', [ok], true).
w3_diagnostic_query(w3_cut_edge, 'w3jc_neg_var_ok/1', [ok], true).
