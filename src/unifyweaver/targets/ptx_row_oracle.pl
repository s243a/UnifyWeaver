:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% ptx_row_oracle.pl - the SWI-Prolog answer a PTX row op must match.
%
% Runs a program's clauses in SWI, one row at a time, with the row
% contract of docs/proposals/PTX_PREDICATE_BODIES.md on top:
%
%   ok(Outputs)    the first answer (the classifier proved it is the only
%                  one)
%   fail           no answer
%   bad(Pos)       a declared ID input (`:- ptx_id_inputs(PI, Ps)`) is not
%                  an integer in 1..N; Pos is the first such head
%                  position. Checked before anything runs ([dot] on #4528).
%   check_failed   another input, or the value of an arithmetic expression
%                  node, is not an integer within +-2^24 (exact mode), or
%                  length/2 was given a negative length, which SWI raises on
%   incomplete     a findall/3 found more answers than its list output's
%                  declared maximum length (note §10.4), or
%                  a recursion with a declared bound
%                  (`:- ptx_bound(PI, max_depth(K))`) made a call past it:
%                  the first call of PI is level 0, a recursive call made
%                  at level D is level D + 1, and a call at level K + 1
%                  ends the row (slice 3, note S4)
%
% Each call of a rule commits to its first answer (outside aggregates and
% searches), as Prolog's ( B1 -> true ; B2 -> true ; ... ) does. The
% classifier has proved there is at most one, so the answer is the same;
% committing also keeps a retry of a later clause from walking into the bound
% after an answer was found, which the row kernel never does.
%
% The goal of once/1, of \+ and of a condition, and the clauses of a rule
% that is called, are solved as SWI solves them (agg: search): a goal in them
% that fails goes back to the next answer of the goal before it. One exception
% is part of the contract (note §10.11, [dot]): a call of a rule with nothing
% left to bind, but variables that occur nowhere else in the clause, is a
% yes/no test. It takes its first proof, so an error that only a second one
% would reach is not raised. In an aggregate (agg: true) every proof counts.
%
% It is written apart from ptx_row_lower.pl on purpose: a small
% interpreter over the clauses (if-then-else, negation, conjunction,
% arithmetic with the exact-mode check on every node, table calls with
% the ID check), and SWI itself for the facts and for named callees.
% Which key a table call checks is the same rule as the lowering: the
% declared key when the call binds all of it, else the bound arguments.
%
%   ?- ptx_row_oracle(near/4, Program, Facts, [ids(7)], [4, 5, 2], R).
%   R = ok([1]).
%
% Tested by tests/test_ptx_rows.py, which compares it with the row
% kernel on the PTX simulator.

:- module(ptx_row_oracle, [
    ptx_row_oracle/6,          % +Name/Arity, +Program, +Facts, +Options, +Inputs, -Result
    ptx_row_oracle_rows/6      % the same for a list of rows, with the facts loaded once
]).

:- use_module(library(lists)).
:- use_module(library(occurs)).
:- use_module(library(apply)).
:- use_module(ptx_fact_load).

fp32_exact_max(16777216).

%% ptx_row_oracle(+PI, +Program, +Facts, +Options, +Inputs, -Result)
%  Options: ids(N) (required; `none` when the predicate has no IDs),
%  mode(ModeList) (required: + and -).
%  bounds(off): lift the declared recursion bounds (ptx_bound/2). This is
%  the method policy's host tier (note section 4, the checked wrapper's
%  host(swi)): the same row contract, every other check kept, for the
%  rows the GPU methods left incomplete.
%  inference_limit(L): a row that takes more than L inferences is
%  incomplete (so an unbounded host run still ends).
ptx_row_oracle(PI, Program, Facts, Options, Inputs, Result) :-
    ptx_row_oracle_rows(PI, Program, Facts, Options, [Inputs], [Result]).

%% ptx_row_oracle_rows(+PI, +Program, +Facts, +Options, +Rows, -Results)
%  ptx_row_oracle/6 for each row, in order. Loading the facts is most of the
%  work, so one module serves all rows; no row changes it, and the inference
%  limit is each row's own. SWI counts a module's first calls a little higher
%  (142 more on near/4), now on the first row only.
ptx_row_oracle_rows(PI, Program, Facts, Options, Rows, Results) :-
    option_req(ids(N), Options),
    option_req(mode(Mode), Options),
    ptx_program_tables(Program, Tables),
    (   member((:- ptx_id_inputs(PI, IdPos0)), Program) -> sort(IdPos0, IdPos) ; IdPos = [] ),
    findall(I, nth1(I, Mode, +), InPos),
    (   memberchk(bounds(off), Options) -> Unbounded = true ; Unbounded = false ),
    Ctx0 = ctx{m:_, n:N, program:Program, tables:Tables, stack:[], unbounded:Unbounded},
    setup_call_cleanup(
        load_module(Program, Facts, M),
        maplist(checked_row(PI, Mode, InPos, IdPos, Ctx0.put(m, M), Options), Rows, Results),
        cleanup_module(M)).

checked_row(PI, Mode, InPos, IdPos, Ctx, Options, Inputs, Result) :-
    pairs_keys_values(InPairs, InPos, Inputs),
    N = Ctx.n,
    (   member(P, IdPos), memberchk(P-V, InPairs), \+ valid_id(V, N)
    ->  Result = bad(P)
    ;   limited_row(PI, Mode, Inputs, Ctx, Options, Result)
    ).

limited_row(PI, Mode, Inputs, Ctx, Options, Result) :-
    (   memberchk(inference_limit(L), Options)
    ->  call_with_inference_limit(row(PI, Mode, Inputs, Ctx, R0), L, LR),
        (   LR == inference_limit_exceeded -> Result = incomplete ; Result = R0 )
    ;   row(PI, Mode, Inputs, Ctx, Result)
    ).

valid_id(V, N) :- integer(N), integer(V), V >= 1, V =< N.

option_req(O, Options) :-
    (   memberchk(O, Options) -> true
    ;   functor(O, F, _), existence_error(ptx_row_oracle_option, F)
    ).

row(PI, Mode, Inputs, Ctx, Result) :-
    (   \+ forall(member(X, Inputs), exact(X))
    ->  Result = check_failed
    ;   catch(row_(PI, Mode, Inputs, Ctx, Result0),
              row_status(S), Result0 = S),
        Result = Result0
    ).

row_(Name/Arity, Mode, Inputs, Ctx, Result) :-
    length(Args, Arity),
    length(TArgs, Arity),
    G =.. [Name|Args],
    T =.. [Name|TArgs],
    findall(I, nth1(I, Mode, +), InPos),
    findall(I, nth1(I, Mode, -), OutPos),
    foldl(bind_input(Args), InPos, Inputs, _),
    maplist(input_pos(TArgs), InPos, Pos),
    (   once(solve(G, T, Pos, Ctx))
    ->  findall(O, ( member(I, OutPos), nth1(I, Args, O) ), Outs),
        Result = ok(Outs)
    ;   Result = fail
    ).

bind_input(Args, I, [X|Xs], Xs) :- nth1(I, Args, X).

input_pos(TArgs, I, V-I) :- nth1(I, TArgs, V).

exact(X) :- integer(X), fp32_exact_max(M), X >= -M, X =< M.

% ---------------------------------------------------------------------------
% A private module holding the program and the facts, for SWI calls.

load_module(Program, Facts, M) :-
    gensym(ptx_row_oracle_m, M),
    forall(( member((:- ptx_table(N/A, _)), Program), atom(N), integer(A) ),
           M:dynamic(N/A)),                       % a table may have no facts
    forall(member(C, Program), add_clause(M, C)),
    forall(member(F, Facts), assertz(M:F)).

add_clause(M, (:- dynamic(Spec))) :- !, M:dynamic(Spec).
add_clause(_, (:- _)) :- !.
add_clause(M, C) :- assertz(M:C).

cleanup_module(M) :-
    forall(( current_predicate(M:P), P = N/A, functor(H, N, A),
             \+ predicate_property(M:H, imported_from(_)) ),
           abolish(M:N/A)).

% ---------------------------------------------------------------------------
% solve(+Goal, +Template, +Pos, +Ctx): Template is the same goal with the
% clause's own variables, unbound; Pos maps template variables of head
% inputs to their head positions (for bad codes).

solve(true, _, _, _) :- !.
solve(fail, _, _, _) :- !, fail.
solve(false, _, _, _) :- !, fail.
solve((A, B), (TA, TB), Pos, Ctx) :- !,
    solve(A, TA, Pos, Ctx),
    solve(B, TB, Pos, Ctx).
solve((C -> T ; E), (TC -> TT ; TE), Pos, Ctx) :- !,
    Ctx1 = Ctx.put(agg, search),
    (   solve(C, TC, Pos, Ctx1) -> solve(T, TT, Pos, Ctx) ; solve(E, TE, Pos, Ctx) ).
solve((C -> T), (TC -> TT), Pos, Ctx) :- !,
    Ctx1 = Ctx.put(agg, search),
    (   solve(C, TC, Pos, Ctx1) -> solve(T, TT, Pos, Ctx) ).
solve(\+ G, \+ TG, Pos, Ctx) :- !,
    Ctx1 = Ctx.put(agg, search),
    \+ solve(G, TG, Pos, Ctx1).
solve(once(G), once(TG), Pos, Ctx) :- !,
    Ctx1 = Ctx.put(agg, search),
    once(solve(G, TG, Pos, Ctx1)).
solve(X is E, _, _, _) :- !,
    eval(E, V),
    (   var(X) -> X = V ; eval(X, VX), VX =:= V ).
solve(G, _, _, _) :-
    compound(G), G =.. [Op, X, Y], cmp(Op), !,
    eval(X, VX), eval(Y, VY),
    G2 =.. [Op, VX, VY],
    call(G2).
solve(aggregate_all(Spec, G, Res), aggregate_all(_, TG, _), Pos, Ctx) :- !,
    aggregate(Spec, G, TG, Res, Pos, Ctx).
solve(findall(T, G, L), findall(_, TG, TL), Pos, Ctx) :- !,
    list_bound(TL, Ctx, M),
    Ctx2 = Ctx.put(agg, true),
    findall(T, solve(G, TG, Pos, Ctx2), Xs),
    length(Xs, N),
    (   M \== none, N > M -> throw(row_status(incomplete)) ; L = Xs ).
solve(member(X, L), _, _, Ctx) :-        % every match, as SWI's library gives them
    list_consumer(member(X, L), Ctx), !,
    lists:member(X, L).
solve(G, _, _, Ctx) :-
    G \= foldl(_, _, _, _),
    list_consumer(G, Ctx), !,
    catch(once(G), error(domain_error(not_less_than_zero, _), _),
          throw(row_status(check_failed))).
solve(foldl(S, L, A0, A), foldl(TS, _, _, _), Pos, Ctx) :-
    list_consumer(foldl(S, L, A0, A), Ctx), !,
    fold(L, S, TS, A0, A, Pos, Ctx).
solve(X = Y, TX = TY, _, Ctx) :- !,      % a list written for a list output (§10.14)
    X = Y,
    returned_list(Ctx, TX, X),
    returned_list(Ctx, TY, Y).
solve(X == Y, _, _, _) :- !, X == Y.
solve(X \== Y, _, _, _) :- !, X \== Y.
solve(X \= Y, _, _, _) :- !, X \= Y.
solve(G, T, Pos, Ctx) :-
    functor(G, N, A),
    (   memberchk((:- ptx_named(N/A)), Ctx.program)
    ->  named_call(G, T, Pos, Ctx)
    ;   memberchk(N/A, Ctx.tables)
    ->  table_call(G, T, Pos, Ctx)
    ;   rule_call(G, T, Pos, Ctx)
    ).

cmp(<). cmp(=<). cmp(>). cmp(>=). cmp(=:=). cmp(=\=).

% Arithmetic: every node's value must be an exact integer.
eval(V, _) :- var(V), !, throw(error(instantiation_error, ptx_row_oracle)).
eval(N, N) :- integer(N), !, ok_value(N).
eval(E, V) :-
    E =.. [Op|Args],
    maplist(eval, Args, Vs),
    E2 =.. [Op|Vs],
    V is E2,
    ok_value(V).

ok_value(V) :- ( exact(V) -> true ; throw(row_status(check_failed)) ).

% A call to a table: check the key, then SWI's own facts.
table_call(G, T, Pos, Ctx) :-
    G =.. [_|Args],
    T =.. [_|TArgs],
    functor(G, N, A),
    findall(I, ( nth1(I, Args, X), nonvar(X) ), Bound),
    (   member((:- ptx_table(N/A, Opts)), Ctx.program),
        memberchk(key(K), Opts), subset(K, Bound)
    ->  Key = K
    ;   Key = Bound
    ),
    forall(member(P, Key), check_id(Args, TArgs, P, Pos, Ctx.n)),
    call(Ctx.m:G).

check_id(Args, TArgs, P, Pos, N) :-
    nth1(P, Args, V),
    (   valid_id(V, N)
    ->  true
    ;   nth1(P, TArgs, TV),
        (   var(TV), member(X-HP, Pos), X == TV
        ->  throw(row_status(bad(HP)))
        ;   throw(error(domain_error(head_input_key, TV), ptx_row_oracle))
        )
    ).

% A named callee: its inputs are IDs, checked in order; then its own
% definition in SWI.
named_call(G, T, Pos, Ctx) :-
    G =.. [_|Args],
    T =.. [_|TArgs],
    forall(( nth1(P, Args, V), nonvar(V) ),
           check_id(Args, TArgs, P, Pos, Ctx.n)),
    once(Ctx.m:G).

% A rule: its clauses in order, with a template copy of each.
rule_call(G, T, Pos, Ctx) :-
    functor(G, N, A),
    functor(H0, N, A),
    findall(H0-B0, ( member(C, Ctx.program), C \= (:- _),
                     ( C = (H0 :- B0) -> true ; C = H0, B0 = true ) ), Cls),
    (   Cls == [] -> existence_error(procedure, N/A) ; true ),
    rec_level(N/A, Ctx, Ctx2),
    T =.. [_|TArgs],
    ( get_dict(agg, Ctx, true) -> Mode = true ; Mode = search ),
    Try = ( member(Cl, Cls),
            copy_term(Cl, H-B),
            copy_term(Cl, TH-TB),
            TH =.. [_|THArgs],
            head_positions(THArgs, TArgs, Pos, Pos2),
            H = G,
            solve(B, TB, Pos2, Ctx2.put(_{head:N/A-TH, clause:TH-TB, agg:Mode})) ),
    (   (   get_dict(agg, Ctx, true) -> true     % inside an aggregate every proof counts
        ;   get_dict(agg, Ctx, search), \+ yes_no(G, T, Ctx)
        )
    ->  call(Try)
    ;   once(Try)
    ),
    G =.. [_|Args],
    maplist(returned_list(Ctx), TArgs, Args).

% A list output of the row that a helper's call or L = [...] has bound is held
% to its declared maximum there, as a findall/3 in the row's own clause is (§10.12).
returned_list(Ctx, TV, V) :-
    (   var(TV), is_list(V), list_bound(TV, Ctx, M), M \== none, length(V, N), N > M
    ->  throw(row_status(incomplete))
    ;   true
    ).

% yes_no(+G, +T, +Ctx): each variable of the call G that is still free stands
% where the template T has a variable that the clause mentions nowhere else.
yes_no(G, T, Ctx) :-
    get_dict(clause, Ctx, C),
    G =.. [_|Args], T =.. [_|TArgs],
    forall(( nth1(I, Args, A), \+ ground(A) ),
           ( nth1(I, TArgs, V), var(V),
             occurrences_of_var(V, T, N), occurrences_of_var(V, C, N) )).

% rec_level(+PI, +Ctx, -Ctx2): enter a frame of PI. A call of PI inside
% one of its own frames is a recursive call, one level deeper; past the
% declared bound it ends the row as incomplete.
rec_level(PI, Ctx, Ctx2) :-
    (   memberchk(PI-D, Ctx.stack)
    ->  L is D + 1,
        (   Ctx.unbounded == false,
            member((:- ptx_bound(PI, max_depth(K))), Ctx.program), L > K
        ->  throw(row_status(incomplete))
        ;   true
        )
    ;   L = 0
    ),
    Ctx2 = Ctx.put(stack, [PI-L|Ctx.stack]).

% aggregate_all/3 (slice 4) as SWI's own: a failure-driven loop over
% every proof of G, in order. The template is evaluated per proof and
% every running sum is checked, as the row kernel's chain of additions
% is. Inside G every rule call enumerates its clauses (agg: true). An
% error inside G (bad, incomplete, check_failed) ends the row.
aggregate(Spec, G, TG, Res, Pos, Ctx) :-
    Ctx2 = Ctx.put(agg, true),
    State = state(none),
    (   solve(G, TG, Pos, Ctx2),
        arg(1, State, A0),
        agg_step(Spec, A0, A1),
        nb_setarg(1, State, A1),
        fail
    ;   arg(1, State, Final)
    ),
    agg_final(Spec, Final, V),
    Res = V.                         % unified, as SWI's (not evaluated)

agg_step(count, A0, A) :- ( A0 == none -> A = 1 ; A is A0 + 1, ok_value(A) ).
agg_step(sum(E), A0, A) :- eval(E, V), ( A0 == none -> A = V ; A is A0 + V, ok_value(A) ).
agg_step(max(E), A0, A) :- eval(E, V), ( A0 == none -> A = V ; A is max(A0, V) ).
agg_step(min(E), A0, A) :- eval(E, V), ( A0 == none -> A = V ; A is min(A0, V) ).

agg_final(count, F, V) :- ( F == none -> V = 0 ; V = F ).
agg_final(sum(_), F, V) :- ( F == none -> V = 0 ; V = F ).
agg_final(max(_), F, F) :- F \== none.
agg_final(min(_), F, F) :- F \== none.

% findall/3 with a list output (note §10.4): every proof of G, as SWI's
% findall/3; an error inside G ends the row. More proofs than the
% declared maximum length of the head output that receives the list make
% the row incomplete, as a recursion past its bound does. A list that is
% not in that predicate's head has no maximum (none): one that stays in its
% clause (note §10.8), or that a helper hands to its caller (§10.12).
list_bound(TL, Ctx, M) :-
    (   get_dict(head, Ctx, PI-TH), Ctx.stack = [PI-0], arg(Pos, TH, X), X == TL
    ->  (   member((:- ptx_list_output(PI, Pos, max_length(M))), Ctx.program)
        ->  true
        ;   throw(error(domain_error(declared_list_output, TL), ptx_row_oracle))
        )
    ;   M = none
    ).

% foldl/4 (note §10.9), as SWI's library defines it: the step's own clauses
% on each element in turn, here so that they run under the row contract.
fold([], _, _, A, A, _, _).
fold([X|Xs], S, TS, A0, A, Pos, Ctx) :-
    S =.. SL, append(SL, [X, A0, A1], GL), G =.. GL,
    TS =.. TSL, append(TSL, [_, _, _], TL), T =.. TL,
    solve(G, T, Pos, Ctx),
    fold(Xs, S, TS, A1, A, Pos, Ctx).

% The goals that read a list, run by SWI's own library, unless the program
% has a predicate of that name.
list_consumer(G, Ctx) :-
    functor(G, N, A),
    memberchk(N/A, [length/2, nth0/3, nth1/3, foldl/4, member/2, memberchk/2]),
    \+ memberchk((:- ptx_named(N/A)), Ctx.program),
    \+ memberchk(N/A, Ctx.tables),
    functor(H, N, A),
    \+ ( member(C, Ctx.program), ( C = H ; C = (H :- _) ) ).

% Head variables of the callee's template that stand for a caller head
% input keep its position. (No findall: it would copy the variables.)
head_positions([], [], _, []).
head_positions([HV|HVs], [CV|CVs], Pos, Out) :-
    (   var(HV), var(CV), member(X-P, Pos), X == CV
    ->  Out = [HV-P|Out1]
    ;   Out = Out1
    ),
    head_positions(HVs, CVs, Pos, Out1).
