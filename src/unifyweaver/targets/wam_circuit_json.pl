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

%% cir_write_json_line(+Stream, +Dict) is det.
cir_write_json_line(Stream, Dict) :-
    json_write(Stream, Dict, [width(0)]),
    nl(Stream).
