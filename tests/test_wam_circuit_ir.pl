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
    cir_decl_wire(Decls, heap_top, grid(0, 16)),
    cir_decl_wire(Decls, struct_ptr, grid(0, 16)).

test(expand_select_to_primitives) :-
    cir_expand_op(select(out, c, t, e), Ops),
    assertion(memberchk(reglu(_, c, t), Ops)),
    assertion(memberchk(affine(out, 0, _), Ops)),
    assertion(\+ memberchk(select(_, _, _, _), Ops)).

test(expand_unroll_deref_steps) :-
    cir_expand_ops([unroll(2, step_deref, a0, a2)], Ops),
    assertion(memberchk(index_read(_, heap_tag, a0), Ops)),
    assertion(memberchk(boolean(_, eq(_, 0)), Ops)),
    % Recursive expansion must eliminate every select/4.
    assertion(\+ memberchk(select(_, _, _, _), Ops)),
    assertion(\+ memberchk(unroll(_, _, _, _), Ops)).

% =====================================================================
% A3: index_read rounding floor(i + 0.5)
% =====================================================================

test(index_read_exact_integer) :-
    mk_machine(4, 4, Decls, S0),
    % heap_val grid allows these ints; heap_tag is grid(0,3) only.
    cir_set_table(S0, heap_val, [10, 20, 30, 40], S1),
    % Read at exact 2.0 → slot 2
    Ops = [affine(idx, 2.0, []), index_read(out, heap_val, idx)],
    cir_eval(Decls, Ops, S1, S2),
    cir_lookup_test(S2, out, 30),
    cir_get_status(S2, ok).

test(index_read_integer_slots) :-
    % Exact mode: only integer indices. floor(i+0.5) is a no-op on ints.
    mk_machine(4, 4, Decls, S0),
    cir_set_table(S0, heap_val, [100, 101, 102, 103], S1),
    Ops1 = [affine(i1, 2, []), index_read(o1, heap_val, i1)],
    cir_eval(Decls, Ops1, S1, S2),
    cir_lookup_test(S2, o1, 102),
    Ops2 = [affine(i2, 3, []), index_read(o2, heap_val, i2)],
    cir_eval(Decls, Ops2, S1, S3),
    cir_lookup_test(S3, o2, 103).

test(index_read_round_helper_a3_smoothed_math) :-
    % Documents A3 floor(i+0.5) math for smoothed mode. Exact mode
    % rejects non-integer indices before calling this helper.
    cir_round_index(3.0, 3),
    cir_round_index(3.4, 3),
    cir_round_index(3.5, 4),
    cir_round_index(3.7, 4),
    cir_round_index(-0.4, 0),
    cir_round_index(-0.6, -1).

% =====================================================================
% Exact-mode FP32 integer contract (A4/A13) — Cases A and B
% =====================================================================

%% Case A: index just below 0.5. FP32 floor(x+0.5)=1; Prolog FP64=0.
%% Exact mode rejects the non-integer index instead of reading.
test(exact_mode_rejects_case_a_nextafter_half_index) :-
    mk_machine(4, 4, Decls, S0),
    cir_set_table(S0, heap_val, [10, 20, 30, 40], S1),
    % np.nextafter(float32(0.5), float32(0.0)) == 0.4999999701976776
    Idx = 0.4999999701976776,
    Ops = [index_read(out, heap_val, Idx)],
    catch((cir_eval(Decls, Ops, S1, _), throw(expected_domain_error)),
          error(domain_error(fp32_exact_int(_), Idx), _),
          true).

test(exact_mode_rejects_fractional_index_read) :-
    mk_machine(4, 4, Decls, S0),
    Ops = [index_read(out, heap_tag, 1.5)],
    catch((cir_eval(Decls, Ops, S0, _), throw(expected_domain_error)),
          error(domain_error(fp32_exact_int(_), 1.5), _),
          true).

%% Case B: affine [2^24, 1, -2^24] on [1,1,1]. LTR partial 2^24+1 is
%% outside ±2^24 (FP32 would round it back to 2^24 and finish at 0).
test(exact_mode_rejects_case_b_affine_overflow) :-
    mk_machine(4, 4, Decls, S0),
    % Use numeric literals so weights are numbers (not -(Max) compounds).
    Ops = [affine(out, 0, [16777216 * 1, 1 * 1, -16777216 * 1])],
    catch((cir_eval(Decls, Ops, S0, _), throw(expected_domain_error)),
          error(domain_error(fp32_exact_int(_), 16777217), _),
          true).

test(exact_mode_accepts_boundary_int) :-
    mk_machine(4, 4, Decls, S0),
    Ops = [affine(out, 0, [16777216 * 1, -16777216 * 1])],
    cir_eval(Decls, Ops, S0, S1),
    cir_lookup_test(S1, out, 0).

test(exact_mode_check_helper) :-
    cir_fp32_exact_int_max(16777216),
    cir_check_exact_int(0, t),
    cir_check_exact_int(16777216, t),
    cir_check_exact_int(-16777216, t),
    catch((cir_check_exact_int(0.5, t), throw(expected_domain_error)),
          error(domain_error(fp32_exact_int(t), 0.5), _),
          true),
    catch((cir_check_exact_int(16777217, t), throw(expected_domain_error)),
          error(domain_error(fp32_exact_int(t), 16777217), _),
          true).

test(deref_k_mismatch_guard) :-
    mk_machine(4, 4, Decls, S0),
    State = S0.put(deref_k, 4),
    Config = config{decls: Decls, deref_k: 8, heap_size: 4, reg_size: 4},
    catch((cir_require_matching_deref_k(Config, State),
           throw(expected_domain_error)),
          error(domain_error(deref_k_mismatch(config=8, state=4), _), _),
          true),
    Config4 = config{decls: Decls, deref_k: 4, heap_size: 4, reg_size: 4},
    cir_require_matching_deref_k(Config4, State).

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
    cir_get_status(S5, St5),
    assertion(St5 == incomplete),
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

% =====================================================================
% Sticky incomplete: no table / heap_top / struct_ptr mutations
% =====================================================================

test(sticky_incomplete_put_variable_noop) :-
    mk_machine(8, 4, _, S0),
    cir_set_incomplete_flag(S0, S1),
    snapshot_state(S1, Snap),
    cir_run_put_variable(1, 0, S1, S2, Status),
    assertion(Status == incomplete),
    assert_state_unchanged(Snap, S2).

test(sticky_incomplete_get_constant_noop) :-
    mk_machine(8, 4, _, S0),
    set_unbound(S0, 0, A0),
    cir_set_wire(A0, heap_top, 1, A1),
    set_reg_ref(A1, 0, 0, A2),
    cir_set_incomplete_flag(A2, A3),
    snapshot_state(A3, Snap),
    cir_run_get_constant(99, 0, A3, A4, Status),
    assertion(Status == incomplete),
    assert_state_unchanged(Snap, A4).

test(sticky_incomplete_unify_value_noop) :-
    mk_machine(8, 4, _, S0),
    set_unbound(S0, 0, A0),
    set_unbound(A0, 1, A1),
    cir_set_wire(A1, heap_top, 2, A2),
    set_reg_ref(A2, 0, 0, A3),
    cir_set_wire(A3, struct_ptr, 1, A4),
    cir_set_incomplete_flag(A4, A5),
    snapshot_state(A5, Snap),
    cir_run_unify_value(0, A5, A6, Status),
    assertion(Status == incomplete),
    assert_state_unchanged(Snap, A6).

% =====================================================================
% Absorbing halt: fail stays fail (no incomplete flip / no mutations)
% =====================================================================

test(absorbing_fail_get_constant_noop) :-
    mk_machine(8, 4, _, S0),
    cir_run_put_variable(1, 0, S0, S1, ok),
    cir_set_fail_flag(S1, S2),
    snapshot_state(S2, Snap),
    cir_run_get_constant(99, 0, S2, S3, Status),
    assertion(Status == fail),
    assert_state_unchanged(Snap, S3),
    ref_wam_get_constant(99, 0, S2, RefS, RefSt),
    assertion(RefSt == fail),
    assert_state_unchanged(Snap, RefS).

test(absorbing_fail_deref_oor_stays_fail) :-
    mk_machine(4, 4, _, S0),
    cir_set_wire(S0, heap_top, 2, S1),
    cir_set_fail_flag(S1, S2),
    snapshot_state(S2, Snap),
    cir_run_deref(4, S2, 99, S3, Result),
    assertion(Result.status == fail),
    assert_state_unchanged(Snap, S3),
    ref_wam_deref(4, S2, 99, RefS, RefR),
    assertion(RefR.status == fail),
    assert_state_unchanged(Snap, RefS).

% =====================================================================
% Direct cir_eval absorbing halt (bypass runner short-circuit)
% =====================================================================

test(direct_eval_put_variable_fail_absorbing) :-
    mk_machine(8, 4, _, S0),
    cir_set_fail_flag(S0, S1),
    direct_eval_put_variable(1, 0, S1, CirS),
    ref_wam_put_variable(1, 0, S1, RefS, _),
    assertion(states_full_equal(CirS, RefS)),
    cir_get_status(CirS, StF), assertion(StF == fail),
    cir_get_wire(CirS, heap_top, Top0), assertion(Top0 =:= 0).

test(direct_eval_put_variable_incomplete_absorbing) :-
    mk_machine(8, 4, _, S0),
    cir_set_incomplete_flag(S0, S1),
    direct_eval_put_variable(1, 0, S1, CirS),
    ref_wam_put_variable(1, 0, S1, RefS, _),
    assertion(states_full_equal(CirS, RefS)),
    cir_get_status(CirS, StI), assertion(StI == incomplete),
    cir_get_wire(CirS, heap_top, Top0), assertion(Top0 =:= 0).

test(direct_eval_get_constant_fail_absorbing) :-
    mk_machine(8, 4, _, S0),
    cir_run_put_variable(1, 0, S0, S1, ok),
    cir_set_fail_flag(S1, S2),
    snapshot_state(S2, Snap),
    direct_eval_get_constant(99, 0, S2, CirS),
    ref_wam_get_constant(99, 0, S2, RefS, _),
    assertion(states_full_equal(CirS, RefS)),
    assert_state_unchanged(Snap, CirS).

test(direct_eval_get_constant_incomplete_absorbing) :-
    mk_machine(8, 4, _, S0),
    cir_run_put_variable(1, 0, S0, S1, ok),
    cir_set_incomplete_flag(S1, S2),
    snapshot_state(S2, Snap),
    direct_eval_get_constant(99, 0, S2, CirS),
    ref_wam_get_constant(99, 0, S2, RefS, _),
    assertion(states_full_equal(CirS, RefS)),
    assert_state_unchanged(Snap, CirS).

test(direct_eval_unify_value_fail_absorbing) :-
    mk_machine(8, 4, _, S0),
    set_unbound(S0, 0, A0),
    set_unbound(A0, 1, A1),
    cir_set_wire(A1, heap_top, 2, A2),
    set_reg_ref(A2, 0, 0, A3),
    cir_set_wire(A3, struct_ptr, 1, A4),
    cir_set_fail_flag(A4, A5),
    snapshot_state(A5, Snap),
    direct_eval_unify_value(0, A5, CirS),
    ref_wam_unify_value(0, A5, RefS, _),
    assertion(states_full_equal(CirS, RefS)),
    assert_state_unchanged(Snap, CirS),
    cir_get_wire(CirS, struct_ptr, SP1), assertion(SP1 =:= 1).

test(direct_eval_unify_value_incomplete_absorbing) :-
    mk_machine(8, 4, _, S0),
    set_unbound(S0, 0, A0),
    set_unbound(A0, 1, A1),
    cir_set_wire(A1, heap_top, 2, A2),
    set_reg_ref(A2, 0, 0, A3),
    cir_set_wire(A3, struct_ptr, 1, A4),
    cir_set_incomplete_flag(A4, A5),
    snapshot_state(A5, Snap),
    direct_eval_unify_value(0, A5, CirS),
    ref_wam_unify_value(0, A5, RefS, _),
    assertion(states_full_equal(CirS, RefS)),
    assert_state_unchanged(Snap, CirS),
    cir_get_wire(CirS, struct_ptr, SP1), assertion(SP1 =:= 1).

% New fail during unify_value still advances struct_ptr (LiveIn was true).
test(direct_eval_unify_value_new_fail_advances_s) :-
    mk_machine(8, 4, _, S0),
    set_con(S0, 0, 3, A0),
    set_con(A0, 1, 4, A1),
    cir_set_wire(A1, heap_top, 2, A2),
    set_reg_ref(A2, 0, 0, A3),
    cir_set_wire(A3, struct_ptr, 1, A4),
    direct_eval_unify_value(0, A4, CirS),
    ref_wam_unify_value(0, A4, RefS, _),
    assertion(states_full_equal(CirS, RefS)),
    cir_get_status(CirS, StF), assertion(StF == fail),
    cir_get_wire(CirS, struct_ptr, SP2), assertion(SP2 =:= 2).

% =====================================================================
% struct_ptr grid(0, H): unify on last heap cell advances S to H
% =====================================================================

test(unify_value_last_heap_cell_advances_s_to_h) :-
    H = 4,
    mk_machine(H, 4, _, S0),
    % Fill heap [0..H): unbound cells; unify Vn=H-1 with S=H-1.
    Last is H - 1,
    fill_unbound_prefix(S0, 0, H, S1),
    cir_set_wire(S1, heap_top, H, S2),
    set_reg_ref(S2, 0, Last, S3),
    cir_set_wire(S3, struct_ptr, Last, S4),
    cir_run_unify_value(0, S4, CirS, CirSt),
    ref_wam_unify_value(0, S4, RefS, RefSt),
    assertion(CirSt == ok),
    assertion(RefSt == ok),
    cir_get_wire(CirS, struct_ptr, H),
    cir_get_wire(RefS, struct_ptr, H).

% =====================================================================
% Grid enforcement
% =====================================================================

test(grid_reject_heap_tag_out_of_range) :-
    mk_machine(4, 4, _, S0),
    catch(
        cir_set_table(S0, heap_tag, [0, 1, 2, 9], _),
        error(domain_error(grid(heap_tag, 0, 3), 9), _),
        true
    ).

test(grid_reject_wire_out_of_range) :-
    mk_machine(4, 4, _, S0),
    catch(
        cir_set_wire(S0, fail, 2, _),
        error(domain_error(grid(fail, 0, 1), 2), _),
        true
    ).

% =====================================================================
% Register operand domain errors at lowering time
% =====================================================================

test(reg_oor_put_variable_domain_error) :-
    Config = config{decls: _, deref_k: 8, heap_size: 8, reg_size: 4},
    catch(
        cir_lower_put_variable(4, 0, Config, _),
        error(domain_error(register_index(0, 4), 4), _),
        true
    ).

test(reg_oor_get_constant_domain_error) :-
    Config = config{decls: _, deref_k: 8, heap_size: 8, reg_size: 4},
    catch(
        cir_lower_get_constant(1, -1, Config, _),
        error(domain_error(register_index(0, 4), -1), _),
        true
    ).

test(reg_oor_unify_value_domain_error) :-
    Config = config{decls: _, deref_k: 8, heap_size: 8, reg_size: 4},
    catch(
        cir_lower_unify_value(99, Config, _),
        error(domain_error(register_index(0, 4), 99), _),
        true
    ).

% =====================================================================
% unify_value: both-bound STR/LIS mismatch → incomplete
% =====================================================================

test(unify_value_str_str_mismatch_incomplete) :-
    mk_machine(8, 4, _, S0),
    cir_tag_str(STR),
    set_heap_cell(S0, 0, STR, 10, A0),
    set_heap_cell(A0, 1, STR, 11, A1),
    cir_set_wire(A1, heap_top, 2, A2),
    set_reg_ref(A2, 0, 0, A3),
    cir_set_wire(A3, struct_ptr, 1, A4),
    cir_run_unify_value(0, A4, CirS, CirSt),
    ref_wam_unify_value(0, A4, RefS, RefSt),
    assertion(CirSt == incomplete),
    assertion(RefSt == incomplete),
    cir_get_wire(CirS, struct_ptr, 1),
    cir_get_wire(RefS, struct_ptr, 1),
    % Heap unchanged
    cir_get_table(CirS, heap_val, HV),
    cir_get_table(A4, heap_val, HV).

test(unify_value_str_vs_con_fails) :-
    mk_machine(8, 4, _, S0),
    cir_tag_str(STR),
    set_heap_cell(S0, 0, STR, 10, A0),
    set_con(A0, 1, 5, A1),
    cir_set_wire(A1, heap_top, 2, A2),
    set_reg_ref(A2, 0, 0, A3),
    cir_set_wire(A3, struct_ptr, 1, A4),
    cir_run_unify_value(0, A4, CirS, CirSt),
    ref_wam_unify_value(0, A4, _RefS, RefSt),
    assertion(CirSt == fail),
    assertion(RefSt == fail),
    cir_get_wire(CirS, struct_ptr, 2).

% =====================================================================
% Randomized full-state parity (circuit vs reference)
% =====================================================================

test(randomized_parity_full_state, [true(NTrials =:= 300)]) :-
    set_random(seed(4411)),
    NTrials = 300,
    forall(between(1, NTrials, _), random_parity_trial).

% ---- helpers (must live inside the plunit unit) ----

cir_lookup_test(State, Name, Expected) :-
    (   get_dict(env, State, Env), get_dict(Name, Env, V)
    ->  true
    ;   cir_get_wire(State, Name, V)
    ),
    assertion(V =:= Expected).

cir_set_incomplete_flag(State0, State) :-
    cir_set_wire(State0, incomplete, 1, S1),
    State = S1.put(status, incomplete).

cir_set_fail_flag(State0, State) :-
    cir_set_wire(State0, fail, 1, S1),
    State = S1.put(status, fail).

%% Direct lower+eval helpers (no runner absorbing short-circuit).
direct_eval_config(State0, Decls, Config) :-
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, heap_tag, H, _),
    cir_decl_table(Decls, reg_tag, R, _),
    Config = config{decls: Decls, deref_k: 8, heap_size: H, reg_size: R}.

direct_eval_put_variable(Xn, Ai, State0, State) :-
    direct_eval_config(State0, Decls, Config),
    cir_lower_put_variable(Xn, Ai, Config, Ops),
    cir_eval(Decls, Ops, State0, State).

direct_eval_get_constant(ConstId, Ai, State0, State) :-
    direct_eval_config(State0, Decls, Config),
    cir_lower_get_constant(ConstId, Ai, Config, Ops),
    cir_eval(Decls, Ops, State0, State).

direct_eval_unify_value(Vn, State0, State) :-
    direct_eval_config(State0, Decls, Config),
    cir_lower_unify_value(Vn, Config, Ops),
    cir_eval(Decls, Ops, State0, State).

fill_unbound_prefix(State, I, H, State) :-
    I >= H, !.
fill_unbound_prefix(State0, I, H, State) :-
    set_unbound(State0, I, S1),
    I1 is I + 1,
    fill_unbound_prefix(S1, I1, H, State).

snapshot_state(State, snap{
    heap_tag: HT, heap_val: HV, reg_tag: RT, reg_val: RV,
    fail: F, incomplete: I, heap_top: Top, struct_ptr: S, mode_read: M,
    status: St
}) :-
    cir_get_table(State, heap_tag, HT),
    cir_get_table(State, heap_val, HV),
    cir_get_table(State, reg_tag, RT),
    cir_get_table(State, reg_val, RV),
    cir_get_wire(State, fail, F),
    cir_get_wire(State, incomplete, I),
    cir_get_wire(State, heap_top, Top),
    cir_get_wire(State, struct_ptr, S),
    cir_get_wire(State, mode_read, M),
    cir_get_status(State, St).

assert_state_unchanged(Snap, State) :-
    snapshot_state(State, Snap2),
    assertion(Snap == Snap2).

states_full_equal(A, B) :-
    snapshot_state(A, Snap),
    snapshot_state(B, Snap).

%% Default deref_k used by runners / ref_wam_* for get/unify.
random_deref_k(8).

random_parity_trial :-
    random_deref_k(K),
    % 0 = exact K-hop chain, 1 = exact (K+1)-hop chain, 2 = generic small heap.
    ChainMode is random(3),
    (   ChainMode =:= 0
    ->  MinH is K + 2                 % cells 0..K
    ;   ChainMode =:= 1
    ->  MinH is K + 3                 % cells 0..(K+1)
    ;   MinH = 4
    ),
    H is MinH + random(4),
    R is 2 + random(3),
    mk_machine(H, R, _, S0),
    random_heap(S0, H, K, ChainMode, S1),
    random_regs(S1, R, H, S2),
    % Prefer pointing a register at the chain head when one was installed.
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
    run_random_op(OpKind, H, R, K, S3, CirS, RefS),
    (   states_full_equal(CirS, RefS)
    ->  true
    ;   snapshot_state(CirS, CSnap),
        snapshot_state(RefS, RSnap),
        format(user_error, 'parity mismatch op=~w~ncircuit=~p~nref=~p~n',
               [OpKind, CSnap, RSnap]),
        fail
    ).

run_random_op(0, _H, R, _K, S0, CirS, RefS) :- !,
    Xn is random(R),
    Ai is random(R),
    cir_run_put_variable(Xn, Ai, S0, CirS, _),
    ref_wam_put_variable(Xn, Ai, S0, RefS, _).
run_random_op(1, _H, R, _K, S0, CirS, RefS) :- !,
    Ai is random(R),
    C is random(20),
    cir_run_get_constant(C, Ai, S0, CirS, _),
    ref_wam_get_constant(C, Ai, S0, RefS, _).
run_random_op(2, _H, R, _K, S0, CirS, RefS) :- !,
    Vn is random(R),
    cir_run_unify_value(Vn, S0, CirS, _),
    ref_wam_unify_value(Vn, S0, RefS, _).
run_random_op(3, H, _R, K, S0, CirS, RefS) :-
    % Prefer exact-K deref when a chain was installed; also probe OOR.
    (   random(2) =:= 0
    ->  DK = K,
        Addr = 0
    ;   DK is 1 + random(K),
        Addr is random(H + 3) - 1
    ),
    cir_run_deref(DK, S0, Addr, CirS, _),
    ref_wam_deref(DK, S0, Addr, RefS, _).

%% random_heap(+State0, +H, +DerefK, +ChainMode, -State)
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

%% install_exact_ref_chain(+State0, +Hops, -State)
%  Build addresses [0,1,...,Hops] with Hops links ending in unbound at Hops.
install_exact_ref_chain(State0, Hops, State) :-
    Hops >= 1,
    Last is Hops,
    numlist(0, Last, Addrs),
    install_ref_chain(State0, Addrs, State).

random_heap_generic(State0, H, State) :-
    HT is random(H + 1),         % 0..H, may leave stale cells above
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

random_cell(0, I, _HT, _MaxLive, 0, I) :- !.          % unbound REF
random_cell(1, I, HT, MaxLive, 0, T) :- !,            % REF chain hop
    (   HT > 0
    ->  T is random(MaxLive + 1)
    ;   T = I
    ).
random_cell(2, _I, _HT, _MaxLive, 1, C) :- !,         % CON
    C is random(20).
random_cell(3, _I, _HT, _MaxLive, 2, C) :- !,         % STR
    C is random(20).
random_cell(_, _I, _HT, _MaxLive, 3, C) :-            % LIS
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
    ->  Addr is H + random(3)     % OOR
    ;   Addr is random(H)
    ),
    cir_list_replace(Tags0, I, 0, Tags1),
    cir_list_replace(Vals0, I, Addr, Vals1),
    I1 is I + 1,
    random_fill_regs(I1, R, H, Tags1, Vals1, Tags, Vals).

%% dot's review of #4413: a wire set outside cir_bind (incomplete, by an
%% out-of-range read) must not be shadowed by an earlier temporary of the
%% same name, or a later instruction would still write.
test(stale_incomplete_temp_does_not_unblock_writes) :-
    mk_machine(4, 2, Decls, S0),
    cir_set_wire(S0, heap_top, 1, S1),
    cir_get_table(S1, heap_tag, Tags0),
    cir_get_table(S1, heap_val, Vals0),
    Config = config{decls: Decls, deref_k: 8, heap_size: 4, reg_size: 2},
    cir_lower_put_variable(0, 0, Config, PV),
    Ops = [affine(incomplete, 0, []),
           affine(bad, 99, []),
           index_read(t, heap_tag, bad) | PV],
    cir_eval(Decls, Ops, S1, S),
    cir_get_status(S, incomplete),
    cir_get_wire(S, heap_top, 1),
    cir_get_table(S, heap_tag, Tags0),
    cir_get_table(S, heap_val, Vals0).

%% An integer index is used as is (no + 0.5), at any size the contract allows.
test(round_index_integer_is_exact) :-
    cir_round_index(8388609, 8388609),
    cir_round_index(16777216, 16777216),
    cir_round_index(3.0, 3).

:- end_tests(wam_circuit_ir).
