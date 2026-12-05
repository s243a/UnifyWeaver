:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% JSON export for WAM Circuit IR (NumPy / numeric backends).
%
% Serializes decls (including grids), initial state, and fully expanded +
% materialized ops so a NumPy evaluator can match the Prolog reference
% evaluator exactly (A3/A4/A13). Atoms in op names and wires become JSON
% strings; numeric literals stay JSON numbers.

:- module(wam_circuit_json, [
    cir_decls_to_json/2,          % +Decls, -Dict
    cir_state_to_json/2,          % +State, -Dict
    cir_op_to_json/2,             % +Op, -Dict
    cir_ops_to_json/2,            % +Ops, -List
    cir_export_eval_case/5,       % +Name, +Decls, +State0, +Ops, -CaseDict
    cir_export_eval_case_json/5,  % +Name, +Decls, +State0, +Ops, -JsonAtom
    cir_export_step_case/6,       % +Name, +Decls, +State0, +Ops, +MaxSteps, -CaseDict
    cir_export_step_case_json/6,  % +Name, +Decls, +State0, +Ops, +MaxSteps, -JsonAtom
    cir_write_json_line/2         % +Stream, +Dict
]).

:- use_module(library(lists)).
:- use_module(library(http/json)).
:- use_module(wam_circuit_ir).

% ---------------------------------------------------------------------------
% Declarations
% ---------------------------------------------------------------------------

%% cir_decls_to_json(+Decls, -Dict) is det.
cir_decls_to_json(decls(Tables, Wires), _{tables: TJson, wires: WJson}) :-
    maplist(cir_table_decl_json, Tables, TJson),
    maplist(cir_wire_decl_json, Wires, WJson).

cir_table_decl_json(state_table(Name, size(N), grid(Lo, Hi)),
                    _{name: NameS, size: N, grid: [Lo, Hi]}) :-
    cir_atom_string(Name, NameS).

cir_wire_decl_json(state_wire(Name, grid(Lo, Hi)),
                   _{name: NameS, grid: [Lo, Hi]}) :-
    cir_atom_string(Name, NameS).

% ---------------------------------------------------------------------------
% State (tables, wires, status — public final-state surface)
% ---------------------------------------------------------------------------

%% cir_state_to_json(+State, -Dict) is det.
cir_state_to_json(State, _{tables: TablesJson, wires: WiresJson, status: StatusS}) :-
    dict_pairs(State.tables, _, TPairs),
    dict_pairs(State.wires, _, WPairs),
    maplist(cir_table_pair_json, TPairs, TEntries),
    dict_create(TablesJson, json, TEntries),
    maplist(cir_wire_pair_json, WPairs, WEntries),
    dict_create(WiresJson, json, WEntries),
    cir_get_status(State, Status),
    cir_atom_string(Status, StatusS).

cir_table_pair_json(Name-Values, Name-Values) :-
    atom(Name),
    must_be(list, Values).

cir_wire_pair_json(Name-Value, Name-Value) :-
    atom(Name),
    number(Value).

% ---------------------------------------------------------------------------
% Ops (fully expanded / materialized primitives)
% ---------------------------------------------------------------------------

%% cir_ops_to_json(+Ops, -List) is det.
cir_ops_to_json(Ops, JsonOps) :-
    maplist(cir_op_to_json, Ops, JsonOps).

%% cir_op_to_json(+Op, -Dict) is det.
cir_op_to_json(affine(Out, Bias, Terms),
               _{op: "affine", out: OutS, bias: Bias, terms: TermsJson}) :- !,
    cir_name_json(Out, OutS),
    must_be(number, Bias),
    maplist(cir_affine_term_json, Terms, TermsJson).
cir_op_to_json(reglu(Out, Gate, Val),
               _{op: "reglu", out: OutS, gate: GateS, val: ValS}) :- !,
    cir_name_json(Out, OutS),
    % Gate/Val may be numeric literals (e.g. table_write of tag 0).
    cir_name_or_number_json(Gate, GateS),
    cir_name_or_number_json(Val, ValS).
cir_op_to_json(boolean(Out, Expr),
               _{op: "boolean", out: OutS, expr: ExprJson}) :- !,
    cir_name_json(Out, OutS),
    cir_bool_expr_json(Expr, ExprJson).
cir_op_to_json(index_read(Out, Table, Index),
               _{op: "index_read", out: OutS, table: TableS, index: IndexJ}) :- !,
    cir_name_json(Out, OutS),
    cir_name_json(Table, TableS),
    cir_name_or_number_json(Index, IndexJ).
cir_op_to_json(param(Out, Init, Mode),
               _{op: "param", out: OutS, init: Init, mode: ModeS}) :- !,
    cir_name_json(Out, OutS),
    must_be(number, Init),
    cir_atom_string(Mode, ModeS).
cir_op_to_json(slot_assign(Table, I, NewName),
               _{op: "slot_assign", table: TableS, index: I, value: NewS}) :- !,
    cir_name_json(Table, TableS),
    must_be(integer, I),
    cir_name_or_number_json(NewName, NewS).
cir_op_to_json(Op, _) :-
    domain_error(circuit_primitive_op, Op).

cir_affine_term_json(W * X, _{w: W, x: XS}) :-
    must_be(number, W),
    cir_name_or_number_json(X, XS).

cir_bool_expr_json(eq(A, B), _{op: "eq", args: [AJ, BJ]}) :- !,
    cir_name_or_number_json(A, AJ),
    cir_name_or_number_json(B, BJ).
cir_bool_expr_json(eq_round(A, B), _{op: "eq_round", args: [AJ, BJ]}) :- !,
    cir_name_or_number_json(A, AJ),
    cir_name_or_number_json(B, BJ).
cir_bool_expr_json(neq(A, B), _{op: "neq", args: [AJ, BJ]}) :- !,
    cir_name_or_number_json(A, AJ),
    cir_name_or_number_json(B, BJ).
cir_bool_expr_json(ge(A, B), _{op: "ge", args: [AJ, BJ]}) :- !,
    cir_name_or_number_json(A, AJ),
    cir_name_or_number_json(B, BJ).
cir_bool_expr_json(gt(A, B), _{op: "gt", args: [AJ, BJ]}) :- !,
    cir_name_or_number_json(A, AJ),
    cir_name_or_number_json(B, BJ).
cir_bool_expr_json(le(A, B), _{op: "le", args: [AJ, BJ]}) :- !,
    cir_name_or_number_json(A, AJ),
    cir_name_or_number_json(B, BJ).
cir_bool_expr_json(lt(A, B), _{op: "lt", args: [AJ, BJ]}) :- !,
    cir_name_or_number_json(A, AJ),
    cir_name_or_number_json(B, BJ).
cir_bool_expr_json(not(E), _{op: "not", args: [EJ]}) :- !,
    cir_bool_expr_json(E, EJ).
cir_bool_expr_json(and(E1, E2), _{op: "and", args: [A1, A2]}) :- !,
    cir_bool_expr_json(E1, A1),
    cir_bool_expr_json(E2, A2).
cir_bool_expr_json(or(E1, E2), _{op: "or", args: [A1, A2]}) :- !,
    cir_bool_expr_json(E1, A1),
    cir_bool_expr_json(E2, A2).
cir_bool_expr_json(Wire, WireS) :-
    atom(Wire), !,
    cir_atom_string(Wire, WireS).
cir_bool_expr_json(N, N) :-
    number(N), !.
cir_bool_expr_json(E, _) :-
    domain_error(boolean_expr, E).

cir_name_json(Name, Str) :-
    atom(Name), !,
    cir_atom_string(Name, Str).
cir_name_json(Name, _) :-
    domain_error(circuit_name, Name).

cir_name_or_number_json(N, N) :-
    number(N), !.
cir_name_or_number_json(Name, Str) :-
    atom(Name), !,
    cir_atom_string(Name, Str).
cir_name_or_number_json(X, _) :-
    domain_error(name_or_number, X).

cir_atom_string(Atom, String) :-
    atom_string(Atom, String).

% ---------------------------------------------------------------------------
% Full eval case: decls + state0 + prepared ops + expected final state
% ---------------------------------------------------------------------------

%% cir_export_eval_case(+Name, +Decls, +State0, +Ops, -Case) is det.
%  Ops may still contain macros; they are prepared (expand+materialize)
%  before serialization and before computing the expected Prolog result.
cir_export_eval_case(Name, Decls, State0, Ops, Case) :-
    cir_compile_ops(Decls, Ops, Compiled),
    cir_eval_compiled(Decls, Compiled, State0, State1),
    cir_decls_to_json(Decls, DeclsJson),
    cir_state_to_json(State0, State0Json),
    cir_ops_to_json(Compiled, OpsJson),
    cir_state_to_json(State1, ExpectedJson),
    cir_atom_string(Name, NameS),
    Case = _{
        name: NameS,
        decls: DeclsJson,
        state0: State0Json,
        ops: OpsJson,
        expected: ExpectedJson
    }.

%% cir_export_eval_case_json(+Name, +Decls, +State0, +Ops, -JsonAtom) is det.
cir_export_eval_case_json(Name, Decls, State0, Ops, JsonAtom) :-
    cir_export_eval_case(Name, Decls, State0, Ops, Case),
    atom_json_dict(JsonAtom, Case, [as(atom)]).

% ---------------------------------------------------------------------------
% Step-mode eval case: decls (code tables, p/done, grids) + compiled step
% ops + per-step expected trace from the exact Prolog step runner
% ---------------------------------------------------------------------------

%% cir_export_step_case(+Name, +Decls, +State0, +Ops, +MaxSteps, -Case) is det.
%  Ops are the step-circuit macros (or already-compiled primitives). They are
%  prepared once via cir_compile_ops/3. expected_trace holds the public state
%  after every cir_run_step_ops/4 until halt or MaxSteps evaluations.
%  expected is the final state of cir_run_steps_ops/5 (including MaxSteps
%  exhaustion → incomplete when still live).
%
%  When State0 is already halted (fail/incomplete/done), also set
%  expected_direct: the full public state from cir_eval_compiled/4 on the
%  compiled step ops (runner bypass). The compiled circuit has no early
%  return; NumPy evaluate_ops must match this direct-eval state.
cir_export_step_case(Name, Decls, State0, Ops, MaxSteps, Case) :-
    must_be(nonneg, MaxSteps),
    cir_compile_ops(Decls, Ops, Compiled),
    cir_step_expected_trace(Decls, Compiled, State0, MaxSteps, TraceStates),
    cir_run_steps_ops(Decls, Compiled, State0, MaxSteps, Final),
    maplist(cir_state_to_json, TraceStates, TraceJson),
    cir_decls_to_json(Decls, DeclsJson),
    cir_state_to_json(State0, State0Json),
    cir_ops_to_json(Compiled, OpsJson),
    cir_state_to_json(Final, FinalJson),
    cir_atom_string(Name, NameS),
    Base = _{
        name: NameS,
        mode: "step",
        decls: DeclsJson,
        state0: State0Json,
        ops: OpsJson,
        max_steps: MaxSteps,
        expected_trace: TraceJson,
        expected: FinalJson
    },
    (   cir_step_trace_halted(State0)
    ->  cir_eval_compiled(Decls, Compiled, State0, Direct),
        cir_state_to_json(Direct, DirectJson),
        Case = Base.put(expected_direct, DirectJson)
    ;   Case = Base
    ).

%% cir_export_step_case_json(+Name, +Decls, +State0, +Ops, +MaxSteps, -JsonAtom)
cir_export_step_case_json(Name, Decls, State0, Ops, MaxSteps, JsonAtom) :-
    cir_export_step_case(Name, Decls, State0, Ops, MaxSteps, Case),
    atom_json_dict(JsonAtom, Case, [as(atom)]).

%% cir_step_expected_trace(+Decls, +Compiled, +State0, +MaxSteps, -States)
%  Mirror cir_run_steps_loop_ops/5's evaluation schedule: one state per
%  cir_run_step_ops/4 call, stopping when fail/incomplete/done is already
%  set on entry or MaxSteps evaluations have been recorded. The Left=<0
%  incomplete injection (no op eval) is not a trace entry; it appears only
%  in the final expected state from cir_run_steps_ops/5.
cir_step_expected_trace(Decls, Compiled, State0, MaxSteps, States) :-
    cir_step_expected_trace_loop(Decls, Compiled, State0, MaxSteps, States).

cir_step_expected_trace_loop(_Decls, _Compiled, _State0, Left, []) :-
    Left =< 0, !.
cir_step_expected_trace_loop(_Decls, _Compiled, State0, _Left, []) :-
    cir_step_trace_halted(State0), !.
cir_step_expected_trace_loop(Decls, Compiled, State0, Left, [State1|Rest]) :-
    cir_run_step_ops(Decls, Compiled, State0, State1),
    Left1 is Left - 1,
    cir_step_expected_trace_loop(Decls, Compiled, State1, Left1, Rest).

cir_step_trace_halted(State) :-
    cir_get_wire(State, fail, Fail),
    cir_get_wire(State, incomplete, Inc),
    cir_get_wire(State, done, Done),
    (   Fail =:= 1
    ;   Inc =:= 1
    ;   Done =:= 1
    ), !.

%% cir_write_json_line(+Stream, +Dict) is det.
cir_write_json_line(Stream, Dict) :-
    json_write(Stream, Dict, [width(0)]),
    nl(Stream).
