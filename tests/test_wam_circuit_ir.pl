:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Milestone 1 parity tests for WAM Circuit IR.
% Covers: IR decls/primitives/macros, exact evaluator (A3/A4), and
% lowerings of deref / put_variable / get_constant / unify_value.
%
% Usage:
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_ir.pl

:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module(library(plunit)).
:- use_module(library(lists)).

:- begin_tests(wam_circuit_ir).

% =====================================================================
% Helpers
% =====================================================================

mk_machine(H, R, Decls, State) :-
    cir_default_decls(H, R, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, State).

%% Install a heap cell (tag, val) at Addr without touching heap_top.
set_heap_cell(State0, Addr, Tag, Val, State) :-
    cir_get_table(State0, heap_tag, Tags0),
    cir_get_table(State0, heap_val, Vals0),
    cir_list_replace(Tags0, Addr, Tag, Tags),
    cir_list_replace(Vals0, Addr, Val, Vals),
    cir_set_table(State0, heap_tag, Tags, S1),
    cir_set_table(S1, heap_val, Vals, State), !.

cir_list_replace([_|T], 0, V, [V|T]) :- !.
cir_list_replace([H|T], I, V, [H|T2]) :-
    I > 0,
    I1 is I - 1,
    cir_list_replace(T, I1, V, T2).

%% Build an unbound REF cell (self-ref) at Addr.
set_unbound(State0, Addr, State) :-
    cir_tag_ref(REF),
    set_heap_cell(State0, Addr, REF, Addr, State), !.

%% Build a constant cell.
set_con(State0, Addr, ConstId, State) :-
    cir_tag_con(CON),
    set_heap_cell(State0, Addr, CON, ConstId, State), !.

%% Point register Reg at heap Addr (as REF).
set_reg_ref(State0, Reg, Addr, State) :-
    cir_tag_ref(REF),
    cir_get_table(State0, reg_tag, Tags0),
    cir_get_table(State0, reg_val, Vals0),
    cir_list_replace(Tags0, Reg, REF, Tags),
    cir_list_replace(Vals0, Reg, Addr, Vals),
    cir_set_table(State0, reg_tag, Tags, S1),
    cir_set_table(S1, reg_val, Vals, State), !.

%% REF chain Addr0 -> Addr1 -> ... -> Last (Last unbound self-ref).
install_ref_chain(State0, Addrs, State) :-
    install_links(State0, Addrs, S1),
    last(Addrs, Last),
    set_unbound(S1, Last, S2),
    HT is Last + 1,
    cir_set_wire(S2, heap_top, HT, State), !.

install_links(State, [_], State) :- !.
install_links(State0, [A, B | Rest], State) :-
    cir_tag_ref(REF),
    set_heap_cell(State0, A, REF, B, S1),
    install_links(S1, [B | Rest], State).

% =====================================================================
% Declarations & macro expansion smoke
% =====================================================================

test(default_decls_shape) :-
    cir_default_decls(16, 8, Decls),
    cir_decl_table(Decls, heap_tag, 16, grid(0, 3)),
    cir_decl_table(Decls, heap_val, 16, _),
    cir_decl_table(Decls, reg_tag, 8, grid(0, 3)),
    cir_decl_wire(Decls, fail, grid(0, 1)),
    cir_decl_wire(Decls, incomplete, grid(0, 1)),
    cir_decl_wire(Decls, heap_top, _).

test(expand_select_to_primitives) :-
    cir_expand_op(select(out, c, t, e), Ops),
    assertion(memberchk(reglu(_, c, t), Ops)),
    assertion(memberchk(affine(out, 0, _), Ops)),
    assertion(\+ memberchk(select(_, _, _, _), Ops)).

test(expand_unroll_deref_steps) :-
    cir_expand_ops([unroll(2, step_deref, a0, a2)], Ops),
    assertion(memberchk(index_read(_, heap_tag, a0), Ops)),
    assertion(memberchk(boolean(_, eq(_, 0)), Ops)).

% =====================================================================
% A3: index_read rounding floor(i + 0.5)
% =====================================================================

test(index_read_exact_integer) :-
    mk_machine(4, 4, Decls, S0),
    cir_set_table(S0, heap_tag, [10, 20, 30, 40], S1),
    % Read at exact 2.0 → slot 2
    Ops = [affine(idx, 2.0, []), index_read(out, heap_tag, idx)],
    cir_eval(Decls, Ops, S1, S2),
    cir_lookup_test(S2, out, 30),
    cir_get_status(S2, ok).

test(index_read_rounds_half_up_via_floor_plus) :-
    % floor(1.5+0.5)=floor(2.0)=2; floor(2.4+0.5)=floor(2.9)=2;
    % floor(2.5+0.5)=floor(3.0)=3; floor(3.7+0.5)=floor(4.2)=4 → OOR
    mk_machine(4, 4, Decls, S0),
    cir_set_table(S0, heap_val, [100, 101, 102, 103], S1),
    Ops1 = [affine(i1, 1.5, []), index_read(o1, heap_val, i1)],
    cir_eval(Decls, Ops1, S1, S2),
    cir_lookup_test(S2, o1, 102),
    Ops2 = [affine(i2, 2.4, []), index_read(o2, heap_val, i2)],
    cir_eval(Decls, Ops2, S1, S3),
    cir_lookup_test(S3, o2, 102),
    Ops3 = [affine(i3, 2.5, []), index_read(o3, heap_val, i3)],
    cir_eval(Decls, Ops3, S1, S4),
    cir_lookup_test(S4, o3, 103).

test(index_read_round_helper) :-
    cir_round_index(3.0, 3),
    cir_round_index(3.4, 3),
    cir_round_index(3.5, 4),
    cir_round_index(3.7, 4),
    cir_round_index(-0.4, 0),
    cir_round_index(-0.6, -1).

% =====================================================================
% A4: out-of-range → incomplete (not clamp / not silent zero-as-ok)
% =====================================================================

test(index_read_oor_incomplete) :-
    mk_machine(4, 4, Decls, S0),
    Ops = [affine(idx, 4.0, []), index_read(out, heap_tag, idx)],
    cir_eval(Decls, Ops, S0, S1),
    cir_get_status(S1, incomplete),
    cir_get_wire(S1, incomplete, 1).

test(index_read_negative_oor_incomplete) :-
    mk_machine(4, 4, Decls, S0),
    Ops = [affine(idx, -1.0, []), index_read(out, heap_tag, idx)],
    cir_eval(Decls, Ops, S0, S1),
    cir_get_status(S1, incomplete).

% =====================================================================
% put_variable — allocation + parity
% =====================================================================

test(put_variable_allocates_unbound) :-
    mk_machine(8, 4, _Decls, S0),
    cir_run_put_variable(1, 0, S0, S1, Status),
    assertion(Status == ok),
    cir_get_wire(S1, heap_top, 1),
    cir_tag_ref(REF),
    cir_get_table(S1, heap_tag, [REF|_]),
    cir_get_table(S1, heap_val, [0|_]),
    % reg 1 and reg 0 point at heap 0
    cir_get_table(S1, reg_val, RegVals),
    nth0(0, RegVals, 0),
    nth0(1, RegVals, 0).

test(put_variable_parity_with_ref) :-
    mk_machine(8, 4, _, S0),
    cir_run_put_variable(2, 1, S0, CirState, CirStatus),
    ref_wam_put_variable(2, 1, S0, RefState, RefStatus),
    assertion(CirStatus == RefStatus),
    assertion(CirStatus == ok),
    cir_get_table(CirState, heap_tag, HT),
    cir_get_table(RefState, heap_tag, HT),
    cir_get_table(CirState, heap_val, HV),
    cir_get_table(RefState, heap_val, HV),
    cir_get_table(CirState, reg_val, RV),
    cir_get_table(RefState, reg_val, RV),
    cir_get_wire(CirState, heap_top, Top),
    cir_get_wire(RefState, heap_top, Top).

test(put_variable_capacity_incomplete) :-
    mk_machine(2, 4, _, S0),
    cir_set_wire(S0, heap_top, 2, S1),
    cir_run_put_variable(0, 1, S1, _S2, Status),
    assertion(Status == incomplete),
    ref_wam_put_variable(0, 1, S1, _, RefStatus),
    assertion(RefStatus == incomplete).

% =====================================================================
% get_constant — bind / match / fail + parity
% =====================================================================

test(get_constant_binds_unbound) :-
    mk_machine(8, 4, _, S0),
    set_unbound(S0, 0, S1),
    cir_set_wire(S1, heap_top, 1, S2),
    set_reg_ref(S2, 0, 0, S3),
    cir_run_get_constant(42, 0, S3, S4, Status),
    assertion(Status == ok),
    cir_tag_con(CON),
    cir_get_table(S4, heap_tag, [CON|_]),
    cir_get_table(S4, heap_val, [42|_]).

test(get_constant_match_succeeds) :-
    mk_machine(8, 4, _, S0),
    set_con(S0, 0, 7, S1),
    cir_set_wire(S1, heap_top, 1, S2),
    set_reg_ref(S2, 0, 0, S3),
    cir_run_get_constant(7, 0, S3, S4, Status),
    assertion(Status == ok),
    cir_get_wire(S4, fail, 0).

test(get_constant_mismatch_fails) :-
    mk_machine(8, 4, _, S0),
    set_con(S0, 0, 7, S1),
    cir_set_wire(S1, heap_top, 1, S2),
    set_reg_ref(S2, 0, 0, S3),
    cir_run_get_constant(9, 0, S3, S4, Status),
    assertion(Status == fail),
    cir_get_wire(S4, fail, 1).

test(get_constant_parity_bind_match_fail) :-
    mk_machine(8, 4, _, S0),
    % bind case
    set_unbound(S0, 0, A0),
    cir_set_wire(A0, heap_top, 1, A1),
    set_reg_ref(A1, 0, 0, A2),
    cir_run_get_constant(5, 0, A2, CirB, CirSB),
    ref_wam_get_constant(5, 0, A2, RefB, RefSB),
    assertion(CirSB == RefSB), assertion(CirSB == ok),
    cir_get_table(CirB, heap_val, HV1), cir_get_table(RefB, heap_val, HV1),
    % match case
    set_con(S0, 0, 5, M0),
    cir_set_wire(M0, heap_top, 1, M1),
    set_reg_ref(M1, 0, 0, M2),
    cir_run_get_constant(5, 0, M2, _CirM, CirSM),
    ref_wam_get_constant(5, 0, M2, _RefM, RefSM),
    assertion(CirSM == RefSM), assertion(CirSM == ok),
    % fail case
    cir_run_get_constant(6, 0, M2, _CirF, CirSF),
    ref_wam_get_constant(6, 0, M2, _RefF, RefSF),
    assertion(CirSF == RefSF), assertion(CirSF == fail).

% =====================================================================
% Variable aliasing & multi-hop deref within K
% =====================================================================

test(deref_multi_hop_within_k) :-
    mk_machine(8, 4, _, S0),
    install_ref_chain(S0, [0, 1, 2], S1),  % 0→1→2(unbound); 2 hops
    cir_run_deref(4, S1, 0, S2, Result),
    assertion(Result.status == ok),
    assertion(Result.addr =:= 2),
    ref_wam_deref(4, S1, 0, _, RefR),
    assertion(RefR.status == ok),
    assertion(RefR.addr =:= 2),
    cir_get_status(S2, ok).

test(deref_var_var_alias_chain) :-
    % X points at Y, Y unbound: put-style alias then get_constant through X
    mk_machine(8, 4, _, S0),
    install_ref_chain(S0, [0, 1], S1),  % 0→1(unbound)
    set_reg_ref(S1, 0, 0, S2),
    cir_run_get_constant(99, 0, S2, S3, Status),
    assertion(Status == ok),
    % Binding lands on the unbound cell at 1
    cir_tag_con(CON),
    cir_get_table(S3, heap_tag, Tags),
    cir_get_table(S3, heap_val, Vals),
    nth0(1, Tags, CON),
    nth0(1, Vals, 99).

test(unify_value_alias_two_unbounds) :-
    mk_machine(8, 4, _, S0),
    set_unbound(S0, 0, A0),
    set_unbound(A0, 1, A1),
    cir_set_wire(A1, heap_top, 2, A2),
    set_reg_ref(A2, 0, 0, A3),          % Vn → cell 0
    cir_set_wire(A3, struct_ptr, 1, A4), % S → cell 1
    cir_run_unify_value(0, A4, CirS, CirSt),
    ref_wam_unify_value(0, A4, RefS, RefSt),
    assertion(CirSt == RefSt),
    assertion(CirSt == ok),
    % D1 aliased to D2: heap[0] = REF(1)
    cir_tag_ref(REF),
    cir_get_table(CirS, heap_tag, Tags),
    cir_get_table(CirS, heap_val, Vals),
    nth0(0, Tags, REF),
    nth0(0, Vals, 1),
    cir_get_table(RefS, heap_val, Vals),
    cir_get_wire(CirS, struct_ptr, 2).

test(unify_value_match_constants) :-
    mk_machine(8, 4, _, S0),
    set_con(S0, 0, 3, A0),
    set_con(A0, 1, 3, A1),
    cir_set_wire(A1, heap_top, 2, A2),
    set_reg_ref(A2, 0, 0, A3),
    cir_set_wire(A3, struct_ptr, 1, A4),
    cir_run_unify_value(0, A4, _, St),
    assertion(St == ok).

test(unify_value_mismatch_fails) :-
    mk_machine(8, 4, _, S0),
    set_con(S0, 0, 3, A0),
    set_con(A0, 1, 4, A1),
    cir_set_wire(A1, heap_top, 2, A2),
    set_reg_ref(A2, 0, 0, A3),
    cir_set_wire(A3, struct_ptr, 1, A4),
    cir_run_unify_value(0, A4, CirS, CirSt),
    ref_wam_unify_value(0, A4, _RefS, RefSt),
    assertion(CirSt == RefSt),
    assertion(CirSt == fail),
    cir_get_wire(CirS, fail, 1).

% =====================================================================
% Chains longer than K → incomplete (not ok/fail)
% =====================================================================

test(deref_chain_longer_than_k_incomplete) :-
    mk_machine(8, 4, _, S0),
    install_ref_chain(S0, [0, 1, 2, 3], S1),  % 3 hops to unbound
    cir_run_deref(2, S1, 0, _, Result),       % K=2 < 3
    assertion(Result.status == incomplete),
    assertion(Result.status \== ok),
    assertion(Result.status \== fail),
    ref_wam_deref(2, S1, 0, _, RefR),
    assertion(RefR.status == incomplete).

test(get_constant_through_long_chain_incomplete) :-
    mk_machine(16, 4, _, S0),
    install_ref_chain(S0, [0, 1, 2, 3, 4, 5, 6, 7, 8], S1), % 8 hops
    set_reg_ref(S1, 0, 0, S2),
    % Default K=8: 8 hops reaches unbound at 8 → ok
    cir_run_get_constant(1, 0, S2, _, StOk),
    assertion(StOk == ok),
    % Build a longer chain that exceeds K=8
    install_ref_chain(S0, [0,1,2,3,4,5,6,7,8,9], S3), % 9 hops
    set_reg_ref(S3, 0, 0, S4),
    cir_run_get_constant(1, 0, S4, S5, StInc),
    assertion(StInc == incomplete),
    cir_get_status(S5, incomplete),
    ref_wam_get_constant(1, 0, S4, _, RefSt),
    assertion(RefSt == incomplete).

% =====================================================================
% Out-of-range addresses → incomplete
% =====================================================================

test(deref_oor_address_incomplete) :-
    mk_machine(4, 4, _, S0),
    cir_set_wire(S0, heap_top, 2, S1),
    cir_run_deref(4, S1, 3, _, Result),  % 3 >= heap_top
    assertion(Result.status == incomplete),
    ref_wam_deref(4, S1, 3, _, RefR),
    assertion(RefR.status == incomplete).

test(deref_negative_incomplete) :-
    mk_machine(4, 4, _, S0),
    cir_set_wire(S0, heap_top, 2, S1),
    cir_run_deref(4, S1, -1, _, Result),
    assertion(Result.status == incomplete).

test(get_constant_oor_reg_target_incomplete) :-
    mk_machine(4, 4, _, S0),
    cir_set_wire(S0, heap_top, 1, S1),
    set_reg_ref(S1, 0, 5, S2),  % points past capacity
    cir_run_get_constant(1, 0, S2, S3, Status),
    assertion(Status == incomplete),
    cir_get_status(S3, incomplete).

% =====================================================================
% End-to-end: put_variable then get_constant (succeed + fail)
% =====================================================================

test(e2e_put_then_get_constant_ok) :-
    mk_machine(8, 4, _, S0),
    cir_run_put_variable(1, 0, S0, S1, ok),
    cir_run_get_constant(123, 0, S1, S2, ok),
    cir_tag_con(CON),
    cir_get_table(S2, heap_tag, [CON|_]),
    cir_get_table(S2, heap_val, [123|_]).

test(e2e_put_get_get_mismatch_fail) :-
    mk_machine(8, 4, _, S0),
    cir_run_put_variable(1, 0, S0, S1, ok),
    cir_run_get_constant(1, 0, S1, S2, ok),
    cir_run_get_constant(2, 0, S2, _S3, fail).

:- end_tests(wam_circuit_ir).

% Local helper: look up SSA/env or wire after eval.
cir_lookup_test(State, Name, Expected) :-
    (   get_dict(env, State, Env), get_dict(Name, Env, V)
    ->  true
    ;   cir_get_wire(State, Name, V)
    ),
    assertion(V =:= Expected).
