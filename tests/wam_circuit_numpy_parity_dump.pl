:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Dump M1 Circuit IR eval cases as JSONL for NumPy exact-parity tests.
%
% Usage (from repo root):
%   swipl -q -g main -t halt tests/wam_circuit_numpy_parity_dump.pl
%
% Each line is one cir_export_eval_case/5 dict: name, decls, state0,
% fully expanded+materialized ops, and expected Prolog final state.

:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../src/unifyweaver/targets/wam_circuit_json').
:- use_module(library(lists)).
:- use_module(library(random)).

main :-
    dump_all_fixtures(user_output),
    halt.

dump_all_fixtures(Stream) :-
    forall(m1_fixture(Name, Decls, State0, Ops),
           (   cir_export_eval_case(Name, Decls, State0, Ops, Case),
               cir_write_json_line(Stream, Case)
           )),
    set_random(seed(4411)),
    NTrials = 300,
    forall(between(1, NTrials, I),
           (   random_fixture(I, Name, Decls, State0, Ops),
               cir_export_eval_case(Name, Decls, State0, Ops, Case),
               cir_write_json_line(Stream, Case)
           )).

% =====================================================================
% Helpers (mirrors tests/test_wam_circuit_ir.pl)
% =====================================================================

mk_machine(H, R, Decls, State) :-
    cir_default_decls(H, R, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, State).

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

set_unbound(State0, Addr, State) :-
    cir_tag_ref(REF),
    set_heap_cell(State0, Addr, REF, Addr, State), !.

set_con(State0, Addr, ConstId, State) :-
    cir_tag_con(CON),
    set_heap_cell(State0, Addr, CON, ConstId, State), !.

set_reg_ref(State0, Reg, Addr, State) :-
    cir_tag_ref(REF),
    cir_get_table(State0, reg_tag, Tags0),
    cir_get_table(State0, reg_val, Vals0),
    cir_list_replace(Tags0, Reg, REF, Tags),
    cir_list_replace(Vals0, Reg, Addr, Vals),
    cir_set_table(State0, reg_tag, Tags, S1),
    cir_set_table(S1, reg_val, Vals, State), !.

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

cir_set_incomplete_flag(State0, State) :-
    cir_set_wire(State0, incomplete, 1, S1),
    State = S1.put(status, incomplete).

cir_set_fail_flag(State0, State) :-
    cir_set_wire(State0, fail, 1, S1),
    State = S1.put(status, fail).

config_for_state(State0, Decls, Config) :-
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, heap_tag, H, _),
    cir_decl_table(Decls, reg_tag, R, _),
    Config = config{decls: Decls, deref_k: 8, heap_size: H, reg_size: R}.

ops_put_variable(Xn, Ai, State0, Decls, Ops) :-
    config_for_state(State0, Decls, Config),
    cir_lower_put_variable(Xn, Ai, Config, Ops).

ops_get_constant(ConstId, Ai, State0, Decls, Ops) :-
    config_for_state(State0, Decls, Config),
    cir_lower_get_constant(ConstId, Ai, Config, Ops).

ops_unify_value(Vn, State0, Decls, Ops) :-
    config_for_state(State0, Decls, Config),
    cir_lower_unify_value(Vn, Config, Ops).

ops_deref(K, Addr, State0, Decls, Ops) :-
    cir_state_decls(State0, Decls),
    cir_lower_deref(K, start_addr, end_addr, incomplete, Ops0),
    Ops = [affine(start_addr, Addr, []) | Ops0].

% =====================================================================
% M1 fixtures (states + lowerings / primitives from test_wam_circuit_ir)
% =====================================================================

m1_fixture(index_read_exact_integer, Decls, S1, Ops) :-
    mk_machine(4, 4, Decls, S0),
    cir_set_table(S0, heap_val, [10, 20, 30, 40], S1),
    Ops = [affine(idx, 2.0, []), index_read(out, heap_val, idx)].

% Former index_read_rounds_{1_5,2_4,2_5} used fractional indices to probe
% A3 floor(i+0.5). Exact mode (A4/A13) rejects non-integer indices, so
% those fixtures were removed rather than loosening the contract. Integer
% slot reads remain below; Case A rejection lives in the native suites.
m1_fixture(index_read_integer_slot_2, Decls, S1, Ops) :-
    mk_machine(4, 4, Decls, S0),
    cir_set_table(S0, heap_val, [100, 101, 102, 103], S1),
    Ops = [affine(i1, 2, []), index_read(o1, heap_val, i1)].

m1_fixture(index_read_integer_slot_3, Decls, S1, Ops) :-
    mk_machine(4, 4, Decls, S0),
    cir_set_table(S0, heap_val, [100, 101, 102, 103], S1),
    Ops = [affine(i2, 3, []), index_read(o2, heap_val, i2)].

m1_fixture(index_read_oor_incomplete, Decls, S0, Ops) :-
    mk_machine(4, 4, Decls, S0),
    Ops = [affine(idx, 4.0, []), index_read(out, heap_tag, idx)].

m1_fixture(index_read_negative_oor_incomplete, Decls, S0, Ops) :-
    mk_machine(4, 4, Decls, S0),
    Ops = [affine(idx, -1.0, []), index_read(out, heap_tag, idx)].

m1_fixture(boolean_and_or_not, Decls, S0, Ops) :-
    mk_machine(4, 4, Decls, S0),
    Ops = [
        affine(a, 1.0, []),
        affine(b, 0.0, []),
        boolean(t1, and(eq(a, 1), not(eq(b, 1)))),
        boolean(t2, or(eq(b, 1), eq(a, 1))),
        boolean(t3, neq(a, b)),
        boolean(t4, ge(a, b)),
        boolean(t5, lt(b, a))
    ].

m1_fixture(affine_reglu_param, Decls, S0, Ops) :-
    mk_machine(8, 4, Decls, S0),
    Ops = [
        param(p, 3.0, frozen),
        affine(x, 1.0, [2.0 * p]),
        boolean(g, eq(x, 7)),
        reglu(y, g, x),
        affine(heap_top, 0, [1 * y])
    ].

m1_fixture(stale_incomplete_blocks_put_variable, Decls, S1, Ops) :-
    mk_machine(4, 2, _, S0),
    cir_set_wire(S0, heap_top, 1, S1),
    ops_put_variable(0, 0, S1, Decls, PV),
    Ops = [affine(incomplete, 0, []), affine(bad, 99, []),
           index_read(t, heap_tag, bad) | PV].

m1_fixture(put_variable_allocates_unbound, Decls, S0, Ops) :-
    mk_machine(8, 4, _, S0),
    ops_put_variable(1, 0, S0, Decls, Ops).

m1_fixture(put_variable_capacity_incomplete, Decls, S1, Ops) :-
    mk_machine(2, 4, _, S0),
    cir_set_wire(S0, heap_top, 2, S1),
    ops_put_variable(0, 1, S1, Decls, Ops).

m1_fixture(get_constant_binds_unbound, Decls, S3, Ops) :-
    mk_machine(8, 4, _, S0),
    set_unbound(S0, 0, S1),
    cir_set_wire(S1, heap_top, 1, S2),
    set_reg_ref(S2, 0, 0, S3),
    ops_get_constant(42, 0, S3, Decls, Ops).

m1_fixture(get_constant_match_succeeds, Decls, S3, Ops) :-
    mk_machine(8, 4, _, S0),
    set_con(S0, 0, 7, S1),
    cir_set_wire(S1, heap_top, 1, S2),
    set_reg_ref(S2, 0, 0, S3),
    ops_get_constant(7, 0, S3, Decls, Ops).

m1_fixture(get_constant_mismatch_fails, Decls, S3, Ops) :-
    mk_machine(8, 4, _, S0),
    set_con(S0, 0, 7, S1),
    cir_set_wire(S1, heap_top, 1, S2),
    set_reg_ref(S2, 0, 0, S3),
    ops_get_constant(9, 0, S3, Decls, Ops).

m1_fixture(deref_multi_hop_within_k, Decls, S1, Ops) :-
    mk_machine(8, 4, _, S0),
    install_ref_chain(S0, [0, 1, 2], S1),
    ops_deref(4, 0, S1, Decls, Ops).

m1_fixture(deref_var_var_alias_get_constant, Decls, S2, Ops) :-
    mk_machine(8, 4, _, S0),
    install_ref_chain(S0, [0, 1], S1),
    set_reg_ref(S1, 0, 0, S2),
    ops_get_constant(99, 0, S2, Decls, Ops).

m1_fixture(unify_value_alias_two_unbounds, Decls, A4, Ops) :-
    mk_machine(8, 4, _, S0),
    set_unbound(S0, 0, A0),
    set_unbound(A0, 1, A1),
    cir_set_wire(A1, heap_top, 2, A2),
    set_reg_ref(A2, 0, 0, A3),
    cir_set_wire(A3, struct_ptr, 1, A4),
    ops_unify_value(0, A4, Decls, Ops).

m1_fixture(unify_value_match_constants, Decls, A4, Ops) :-
    mk_machine(8, 4, _, S0),
    set_con(S0, 0, 3, A0),
    set_con(A0, 1, 3, A1),
    cir_set_wire(A1, heap_top, 2, A2),
    set_reg_ref(A2, 0, 0, A3),
    cir_set_wire(A3, struct_ptr, 1, A4),
    ops_unify_value(0, A4, Decls, Ops).

m1_fixture(unify_value_mismatch_fails, Decls, A4, Ops) :-
    mk_machine(8, 4, _, S0),
    set_con(S0, 0, 3, A0),
    set_con(A0, 1, 4, A1),
    cir_set_wire(A1, heap_top, 2, A2),
    set_reg_ref(A2, 0, 0, A3),
    cir_set_wire(A3, struct_ptr, 1, A4),
    ops_unify_value(0, A4, Decls, Ops).

m1_fixture(deref_chain_longer_than_k_incomplete, Decls, S1, Ops) :-
    mk_machine(8, 4, _, S0),
    install_ref_chain(S0, [0, 1, 2, 3], S1),
    ops_deref(2, 0, S1, Decls, Ops).

m1_fixture(get_constant_through_long_chain_ok, Decls, S2, Ops) :-
    mk_machine(16, 4, _, S0),
    install_ref_chain(S0, [0, 1, 2, 3, 4, 5, 6, 7, 8], S1),
    set_reg_ref(S1, 0, 0, S2),
    ops_get_constant(1, 0, S2, Decls, Ops).

m1_fixture(get_constant_through_long_chain_incomplete, Decls, S4, Ops) :-
    mk_machine(16, 4, _, S0),
    install_ref_chain(S0, [0,1,2,3,4,5,6,7,8,9], S3),
    set_reg_ref(S3, 0, 0, S4),
    ops_get_constant(1, 0, S4, Decls, Ops).

m1_fixture(deref_oor_address_incomplete, Decls, S1, Ops) :-
    mk_machine(4, 4, _, S0),
    cir_set_wire(S0, heap_top, 2, S1),
    ops_deref(4, 3, S1, Decls, Ops).

m1_fixture(deref_negative_incomplete, Decls, S1, Ops) :-
    mk_machine(4, 4, _, S0),
    cir_set_wire(S0, heap_top, 2, S1),
    ops_deref(4, -1, S1, Decls, Ops).

m1_fixture(get_constant_oor_reg_target_incomplete, Decls, S2, Ops) :-
    mk_machine(4, 4, _, S0),
    cir_set_wire(S0, heap_top, 1, S1),
    set_reg_ref(S1, 0, 5, S2),
    ops_get_constant(1, 0, S2, Decls, Ops).

m1_fixture(direct_eval_put_variable_fail_absorbing, Decls, S1, Ops) :-
    mk_machine(8, 4, _, S0),
    cir_set_fail_flag(S0, S1),
    ops_put_variable(1, 0, S1, Decls, Ops).

m1_fixture(direct_eval_put_variable_incomplete_absorbing, Decls, S1, Ops) :-
    mk_machine(8, 4, _, S0),
    cir_set_incomplete_flag(S0, S1),
    ops_put_variable(1, 0, S1, Decls, Ops).

m1_fixture(direct_eval_get_constant_fail_absorbing, Decls, S2, Ops) :-
    mk_machine(8, 4, _, S0),
    ops_put_variable(1, 0, S0, Decls, PutOps),
    cir_eval(Decls, PutOps, S0, S1),
    cir_set_fail_flag(S1, S2),
    ops_get_constant(99, 0, S2, Decls, Ops).

m1_fixture(direct_eval_get_constant_incomplete_absorbing, Decls, S2, Ops) :-
    mk_machine(8, 4, _, S0),
    ops_put_variable(1, 0, S0, Decls, PutOps),
    cir_eval(Decls, PutOps, S0, S1),
    cir_set_incomplete_flag(S1, S2),
    ops_get_constant(99, 0, S2, Decls, Ops).

m1_fixture(direct_eval_unify_value_fail_absorbing, Decls, A5, Ops) :-
    mk_machine(8, 4, _, S0),
    set_unbound(S0, 0, A0),
    set_unbound(A0, 1, A1),
    cir_set_wire(A1, heap_top, 2, A2),
    set_reg_ref(A2, 0, 0, A3),
    cir_set_wire(A3, struct_ptr, 1, A4),
    cir_set_fail_flag(A4, A5),
    ops_unify_value(0, A5, Decls, Ops).

m1_fixture(direct_eval_unify_value_incomplete_absorbing, Decls, A5, Ops) :-
    mk_machine(8, 4, _, S0),
    set_unbound(S0, 0, A0),
    set_unbound(A0, 1, A1),
    cir_set_wire(A1, heap_top, 2, A2),
    set_reg_ref(A2, 0, 0, A3),
    cir_set_wire(A3, struct_ptr, 1, A4),
    cir_set_incomplete_flag(A4, A5),
    ops_unify_value(0, A5, Decls, Ops).

m1_fixture(index_read_oor_while_fail_absorbing, Decls, S1, Ops) :-
    mk_machine(4, 4, Decls, S0),
    cir_set_fail_flag(S0, S1),
    Ops = [affine(idx, 9.0, []), index_read(out, heap_tag, idx)].

m1_fixture(select_macro_expand, Decls, S0, Ops) :-
    mk_machine(16, 4, Decls, S0),
    Ops = [
        affine(c, 1.0, []),
        affine(t, 5.0, []),
        affine(e, 9.0, []),
        select(out, c, t, e),
        affine(heap_top, 0, [1 * out])
    ].

m1_fixture(table_write_masked_slot, Decls, S1, Ops) :-
    mk_machine(4, 4, Decls, S0),
    cir_set_table(S0, heap_val, [1, 2, 3, 4], S1),
    Ops = [
        affine(idx, 2.0, []),
        affine(en, 1.0, []),
        affine(v, 99.0, []),
        table_write(heap_val, idx, v, en)
    ].

% =====================================================================
% Seeded randomized fixtures (same generator as M1 randomized_parity)
% =====================================================================

random_fixture(I, Name, Decls, State0, Ops) :-
    random_deref_k(K),
    ChainMode is random(3),
    (   ChainMode =:= 0
    ->  MinH is K + 2
    ;   ChainMode =:= 1
    ->  MinH is K + 3
    ;   MinH = 4
    ),
    H is MinH + random(4),
    R is 2 + random(3),
    mk_machine(H, R, _, S0),
    random_heap(S0, H, K, ChainMode, S1),
    random_regs(S1, R, H, S2),
    (   ChainMode =< 1
    ->  set_reg_ref(S2, 0, 0, S2b)
    ;   S2b = S2
    ),
    HaltKind is random(3),
    (   HaltKind =:= 0
    ->  cir_set_incomplete_flag(S2b, S3)
    ;   HaltKind =:= 1
    ->  cir_set_fail_flag(S2b, S3)
    ;   S3 = S2b
    ),
    OpKind is random(4),
    random_ops(OpKind, H, R, K, S3, Decls, Ops),
    State0 = S3,
    format(atom(Name), 'random_~d_op~d', [I, OpKind]).

random_deref_k(8).

random_ops(0, _H, R, _K, S0, Decls, Ops) :- !,
    Xn is random(R),
    Ai is random(R),
    ops_put_variable(Xn, Ai, S0, Decls, Ops).
random_ops(1, _H, R, _K, S0, Decls, Ops) :- !,
    Ai is random(R),
    C is random(20),
    ops_get_constant(C, Ai, S0, Decls, Ops).
random_ops(2, _H, R, _K, S0, Decls, Ops) :- !,
    Vn is random(R),
    ops_unify_value(Vn, S0, Decls, Ops).
random_ops(3, H, _R, K, S0, Decls, Ops) :-
    (   random(2) =:= 0
    ->  DK = K,
        Addr = 0
    ;   DK is 1 + random(K),
        Addr is random(H + 3) - 1
    ),
    ops_deref(DK, Addr, S0, Decls, Ops).

random_heap(State0, H, K, ChainMode, State) :-
    (   ChainMode =:= 0
    ->  install_exact_ref_chain(State0, K, S1)
    ;   ChainMode =:= 1
    ->  install_exact_ref_chain(State0, K + 1, S1)
    ;   random_heap_generic(State0, H, S1)
    ),
    SPMax is min(H, 3),
    (   SPMax =< 0 -> SP = 0 ; SP is random(SPMax) ),
    cir_set_wire(S1, struct_ptr, SP, State).

install_exact_ref_chain(State0, Hops, State) :-
    Hops >= 1,
    Last is Hops,
    numlist(0, Last, Addrs),
    install_ref_chain(State0, Addrs, State).

random_heap_generic(State0, H, State) :-
    HT is random(H + 1),
    MaxLive is max(0, HT - 1),
    cir_get_table(State0, heap_tag, Tags0),
    cir_get_table(State0, heap_val, Vals0),
    random_fill_heap(0, H, HT, MaxLive, Tags0, Vals0, Tags, Vals),
    cir_set_table(State0, heap_tag, Tags, S1),
    cir_set_table(S1, heap_val, Vals, S2),
    cir_set_wire(S2, heap_top, HT, State).

random_fill_heap(I, H, _, _, Tags, Vals, Tags, Vals) :-
    I >= H, !.
random_fill_heap(I, H, HT, MaxLive, Tags0, Vals0, Tags, Vals) :-
    Kind is random(5),
    random_cell(Kind, I, HT, MaxLive, Tag, Val),
    cir_list_replace(Tags0, I, Tag, Tags1),
    cir_list_replace(Vals0, I, Val, Vals1),
    I1 is I + 1,
    random_fill_heap(I1, H, HT, MaxLive, Tags1, Vals1, Tags, Vals).

random_cell(0, I, _HT, _MaxLive, 0, I) :- !.
random_cell(1, I, HT, MaxLive, 0, T) :- !,
    (   HT > 0
    ->  T is random(MaxLive + 1)
    ;   T = I
    ).
random_cell(2, _I, _HT, _MaxLive, 1, C) :- !,
    C is random(20).
random_cell(3, _I, _HT, _MaxLive, 2, C) :- !,
    C is random(20).
random_cell(_, _I, _HT, _MaxLive, 3, C) :-
    C is random(20).

random_regs(State0, R, H, State) :-
    cir_get_table(State0, reg_tag, Tags0),
    cir_get_table(State0, reg_val, Vals0),
    random_fill_regs(0, R, H, Tags0, Vals0, Tags, Vals),
    cir_set_table(State0, reg_tag, Tags, S1),
    cir_set_table(S1, reg_val, Vals, State).

random_fill_regs(I, R, _, Tags, Vals, Tags, Vals) :-
    I >= R, !.
random_fill_regs(I, R, H, Tags0, Vals0, Tags, Vals) :-
    (   random(5) =:= 0
    ->  Addr is H + random(3)
    ;   Addr is random(H)
    ),
    cir_list_replace(Tags0, I, 0, Tags1),
    cir_list_replace(Vals0, I, Addr, Vals1),
    I1 is I + 1,
    random_fill_regs(I1, R, H, Tags1, Vals1, Tags, Vals).
