:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Test-only reference for unflattened WAM clause bodies.
%
% Lives in the test tree (tests/wam_circuit_nested_oracle.pl), not in the
% Python package and not on the compiler path. It runs the original
% instruction order. Nested get/put_structure and get/put_list use a
% structure-context stack with the same push and pop rules as
% WamRuntime.py _begin_write_ctx / _finish_write_ctx and the read twins:
% the current frame is pushed only when already in that mode, a finished
% frame is popped, and finishing a nested write does not resume a
% suspended read frame (mode stays write). allocate and deallocate do
% not clear X or A. A Y operand is valid only while a frame is live
% (after allocate, before deallocate); otherwise oracle_run/4 raises.
% X02 and X2 are one register, via the encoder's register_bank_index/3.
% call and execute of a defined user predicate read A1..AN and unify
% them with that predicate. execute does not return to the caller.

:- module(wam_circuit_nested_oracle, [
    oracle_run/4   % +Items, +Query, -Status, -Answer
]).

:- use_module('../src/unifyweaver/targets/wam_circuit_target').

%% oracle_run(+Items, +Query, -Status, -Answer) is det.
%  Status is ok or fail. On ok, Answer is the argument list after the
%  clause. On fail, Answer is [].
oracle_run(Items, Query, Status, Answer) :-
    length(Query, N),
    copy_term(Query, Work),
    empty_state(S0),
    load_args(Work, 0, S0, S1),
    (   catch(run_items(Items, S1, S2), oracle_fail, fail)
    ->  read_args(0, N, S2, Answer0),
        copy_term(Answer0, Answer),
        Status = ok
    ;   Status = fail,
        Answer = []
    ).

empty_state(s(write, [], [], [], 0)).

load_args([], _, S, S).
load_args([A|As], I, S0, S) :-
    reg_put(S0, a-I, A, S1),
    I1 is I + 1,
    load_args(As, I1, S1, S).

read_args(I, N, _, []) :- I >= N, !.
read_args(I, N, S, [A|As]) :-
    reg_get(S, a-I, A),
    I1 is I + 1,
    read_args(I1, N, S, As).

run_items([], S, S) :- !.
run_items([proceed|_], S, S) :- !.
run_items([execute(Tok)|_], S0, S) :- !,
    require_y_live(execute(Tok), S0),
    run_callee(Tok, S0, S).
run_items([Instr|Rest], S0, S) :-
    require_y_live(Instr, S0),
    step(Instr, S0, S1),
    run_items(Rest, S1, S).

step(allocate, s(M, W, R, Regs, D), s(M, W, R, Regs, D1)) :- !,
    D1 is D + 1.
step(deallocate, s(M, W, R, Regs, D), s(M, W, R, Regs, D1)) :- !,
    D1 is D - 1.
step(label(_), S, S) :- !.
step(get_structure(FS, Reg), S0, S) :- !,
    structure_spec(FS, Name, Arity),
    reg_get(S0, Reg, Val),
    (   var(Val)
    ->  build_open(Name, Arity, Term),
        Val = Term,
        reg_put(S0, Reg, Term, S1),
        begin_frame(write, S1, Term, S)
    ;   functor(Val, Name, Arity)
    ->  begin_frame(read, S0, Val, S)
    ;   throw(oracle_fail)
    ).
step(put_structure(FS, Reg), S0, S) :- !,
    structure_spec(FS, Name, Arity),
    build_open(Name, Arity, Term),
    bind_x_slot(Reg, S0, Term),
    reg_put(S0, Reg, Term, S1),
    begin_frame(write, S1, Term, S).
step(get_list(Reg), S0, S) :- !,
    reg_get(S0, Reg, Val),
    (   var(Val)
    ->  Term = [_|_],
        Val = Term,
        reg_put(S0, Reg, Term, S1),
        begin_frame(write, S1, Term, S)
    ;   Val = [_|_]
    ->  begin_frame(read, S0, Val, S)
    ;   throw(oracle_fail)
    ).
step(put_list(Reg), S0, S) :- !,
    Term = [_|_],
    bind_x_slot(Reg, S0, Term),
    reg_put(S0, Reg, Term, S1),
    begin_frame(write, S1, Term, S).
step(unify_variable(Reg), S0, S) :- !,
    take_arg(S0, Arg, S1),
    reg_put(S1, Reg, Arg, S).
step(unify_value(Reg), S0, S) :- !,
    take_arg(S0, Arg, S1),
    reg_get(S1, Reg, Val),
    oracle_unify(Val, Arg),
    S = S1.
step(unify_constant(Text), S0, S) :- !,
    take_arg(S0, Arg, S),
    wam_circuit_target:constant_term(Text, Const),
    oracle_unify(Arg, Const).
step(set_variable(Reg), S0, S) :- !,
    force_write(S0, S1),
    take_arg(S1, Arg, S2),
    reg_put(S2, Reg, Arg, S).
step(set_value(Reg), S0, S) :- !,
    force_write(S0, S1),
    take_arg(S1, Arg, S2),
    reg_get(S2, Reg, Val),
    oracle_unify(Val, Arg),
    S = S2.
step(set_constant(Text), S0, S) :- !,
    force_write(S0, S1),
    take_arg(S1, Arg, S),
    wam_circuit_target:constant_term(Text, Const),
    oracle_unify(Arg, Const).
step(get_variable(X, A), S0, S) :- !,
    reg_get(S0, A, Val),
    reg_put(S0, X, Val, S).
step(get_value(X, A), S0, S) :- !,
    reg_get(S0, X, VX),
    reg_get(S0, A, VA),
    oracle_unify(VX, VA),
    S = S0.
step(put_variable(X, A), S0, S) :- !,
    reg_put(S0, X, V, S1),
    reg_put(S1, A, V, S).
step(put_value(X, A), S0, S) :- !,
    reg_get(S0, X, Val),
    reg_put(S0, A, Val, S).
step(put_unsafe_value(X, A), S0, S) :- !,
    step(put_value(X, A), S0, S).
step(get_constant(Text, Reg), S0, S) :- !,
    wam_circuit_target:constant_term(Text, Const),
    reg_get(S0, Reg, Val),
    oracle_unify(Val, Const),
    S = S0.
step(put_constant(Text, Reg), S0, S) :- !,
    wam_circuit_target:constant_term(Text, Const),
    reg_put(S0, Reg, Const, S).
step(call(Tok, _), S0, S) :- !,
    run_callee(Tok, S0, S).
step(Instr, _, _) :-
    throw(error(oracle_unsupported(Instr),
                context(wam_circuit_nested_oracle:step/3,
                        'instruction is outside the nested-oracle subset'))).

oracle_unify(A, B) :-
    (   A = B
    ->  true
    ;   throw(oracle_fail)
    ).

structure_spec(FS, Name, Arity) :-
    wam_circuit_target:functor_term(FS, Name/Arity).

build_open(Name, Arity, Term) :-
    functor(Term, Name, Arity).

%% begin_frame(+Mode, +S0, +Term, -S)
%  Push the current frame only when already in Mode; otherwise replace
%  it. Matches _begin_write_ctx / _begin_read_ctx.
begin_frame(Mode, s(Cur, W, R, Regs, D), Term, s(Mode, W1, R1, Regs, D)) :-
    (   Mode == write
    ->  push_ctx(Cur, write, W, Term, W1),
        R1 = R
    ;   push_ctx(Cur, read, R, Term, R1),
        W1 = W
    ).

push_ctx(Mode, Mode, [Top|Rest], Term, [ctx(Term, 1), Top|Rest]) :- !.
push_ctx(_, _, [_|Rest], Term, [ctx(Term, 1)|Rest]) :- !.
push_ctx(_, _, [], Term, [ctx(Term, 1)]).

%% An unbound X register is a structure slot. put_structure / put_list
%% bind it. An A register is overwritten and the old value is left alone.
bind_x_slot(Reg, S, Term) :-
    (   wam_circuit_target:register_bank_index(Reg, x, Index),
        S = s(_, _, _, Regs, _),
        reg_lookup(Regs, x-Index, Old),
        var(Old)
    ->  Old = Term
    ;   true
    ).

force_write(s(write, W, R, Regs, D), s(write, W, R, Regs, D)) :- !.
force_write(s(_, W, R, Regs, D), s(write, W, R, Regs, D)).

take_arg(s(Mode, W, R, Regs, D), Arg, S) :-
    (   Mode == read
    ->  R = [ctx(Term, I)|RRest],
        arg(I, Term, Arg),
        I1 is I + 1,
        normalize(s(read, W, [ctx(Term, I1)|RRest], Regs, D), S)
    ;   Mode == write,
        W = [ctx(Term, I)|WRest],
        arg(I, Term, Arg),
        I1 is I + 1,
        normalize(s(write, [ctx(Term, I1)|WRest], R, Regs, D), S)
    ), !.
take_arg(_, _, _) :-
    throw(oracle_fail).

%% Pop frames whose next index is past the end. Mode is left as it is,
%% including when the active stack becomes empty.
normalize(s(write, [ctx(Term, I)|W], R, Regs, D), S) :-
    functor(Term, _, Arity),
    I > Arity, !,
    normalize(s(write, W, R, Regs, D), S).
normalize(s(read, W, [ctx(Term, I)|R], Regs, D), S) :-
    functor(Term, _, Arity),
    I > Arity, !,
    normalize(s(read, W, R, Regs, D), S).
normalize(S, S).

require_y_live(Instr, s(_, _, _, _, Depth)) :-
    (   Depth > 0
    ->  true
    ;   y_operand(Instr, Reg)
    ->  throw(error(oracle_invalid_program(Instr, Reg),
                    context(wam_circuit_nested_oracle:require_y_live/2,
                            'Y register used with no live frame')))
    ;   true
    ).

y_operand(Instr, Reg) :-
    wam_circuit_target:item_register(Instr, Reg),
    wam_circuit_target:register_bank_index(Reg, y, _),
    !.

%% run_callee(+Tok, +S0, -S) is det.
%  Read A1..AN and unify them with the user predicate named by Tok.
%  The argument terms are the register cells, so a successful fact
%  binds those cells in place. A failing fact is oracle_fail.
run_callee(Tok, S0, S) :-
    wam_circuit_target:pred_token(Tok, Name/Arity),
    (   current_predicate(user:Name/Arity)
    ->  read_args(0, Arity, S0, Args),
        Goal =.. [Name|Args],
        (   catch(call(user:Goal), _, fail)
        ->  S = S0
        ;   throw(oracle_fail)
        )
    ;   throw(error(oracle_unsupported(call(Tok)),
                    context(wam_circuit_nested_oracle:run_callee/3,
                            'callee is not a defined user predicate')))
    ).

reg_put(s(M, W, R, Regs, D), Key0, Val, s(M, W, R, Regs1, D)) :-
    reg_key(Key0, Key),
    reg_store(Regs, Key, Val, Regs1).

reg_get(s(_, _, _, Regs, _), Key0, Val) :-
    reg_key(Key0, Key),
    (   reg_lookup(Regs, Key, Val)
    ->  true
    ;   Val = _
    ).

reg_key(Bank-Index, Bank-Index) :-
    integer(Index), !.
reg_key(Reg, Bank-Index) :-
    wam_circuit_target:register_bank_index(Reg, Bank, Index), !.
reg_key(Reg, _) :-
    throw(error(oracle_unsupported(Reg),
                context(wam_circuit_nested_oracle:reg_key/2,
                        'register operand does not parse'))).

reg_store([], Key, Val, [Key-Val]).
reg_store([Key-_|Rest], Key, Val, [Key-Val|Rest]) :- !.
reg_store([E|Rest], Key, Val, [E|Out]) :-
    reg_store(Rest, Key, Val, Out).

reg_lookup([Key-Val|_], Key, Val) :- !.
reg_lookup([_|Rest], Key, Val) :-
    reg_lookup(Rest, Key, Val).
