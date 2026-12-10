:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% A15 Slice 1b — 1/2/4/8-tick capacity parity tests (local / optional).
%
% Not wired into .github/workflows/test.yml (no required CI expansion).
%
% Usage (from repo root):
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_capacity.pl

:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../src/unifyweaver/targets/wam_circuit_bundle').
:- use_module('../src/unifyweaver/targets/wam_circuit_capacity').
:- use_module(library(plunit)).
:- use_module(library(lists)).

:- begin_tests(wam_circuit_capacity).

test(serial_unroll_parity_all_workloads_budgets) :-
    capacity_workload_names(Names),
    capacity_budgets(Budgets),
    forall(member(Name, Names),
           forall(member(B, Budgets),
                  (   capacity_workload(Name, _Decls, S0),
                      capacity_run_serial_call(S0, B, Got, _Status, _Split),
                      capacity_oracle_ticks(S0, B, Ref, _Inside),
                      assertion(capacity_states_equal(Got, Ref))
                  ))).

test(early_halt_parity_budget_gt_program) :-
    capacity_workload(straight_writes_early_halt, _D, S0),
    capacity_budgets(Budgets),
    forall(member(B, Budgets),
           (   capacity_run_serial_call(S0, B, Got, Status, Split),
               capacity_oracle_ticks(S0, B, Ref, Inside),
               assertion(capacity_states_equal(Got, Ref)),
               assertion(Status == ok),
               % Program finishes in 2 ticks; budget 1 stops mid-program.
               (   B >= 2
               ->  cir_get_wire(Got, done, 1),
                   assertion(Inside =:= 2),
                   Cont is Split.ticks_via_continuation,
                   assertion(Cont =:= 0)
               ;   cir_get_wire(Got, done, 0),
                   assertion(Inside =:= 1),
                   Cont1 is Split.ticks_via_continuation,
                   assertion(Cont1 =:= 1)
               )
           )).

test(guard_rejection_bundle_matches_one_ref_step) :-
    capacity_workload(straight_writes_guard_reject, _D, S0),
    % Bundle guard must fail (heap_top = H-1); fallback = 1 exact step.
    \+ bundle_k2_put_constant_guard(S0, 2),
    bundle_run_pass(S0, 2, Got, _Status, Info),
    assertion(Info == info{mode:fallback, steps:1}),
    ref_wam_step(S0, Ref, _),
    assertion(capacity_states_equal(Got, Ref)).

test(bundle_window_parity_straight_writes) :-
    capacity_workload(straight_writes, _D, S0),
    capacity_budgets(Budgets),
    forall(member(B, Budgets),
           (   capacity_run_bundle_window(S0, B, Got, _St, Split),
               capacity_oracle_ticks(S0, B, Ref, _Inside),
               assertion(capacity_states_equal(Got, Ref)),
               Total is Split.ticks_inside_call + Split.ticks_via_fallback,
               assertion(Total =:= B ; capacity_halted_state(Got))
           )).

test(bundle_unsupported_on_nested_and_pdl) :-
    assertion(\+ capacity_bundle_supported(nested_calls)),
    assertion(\+ capacity_bundle_supported(compound_pdl)),
    assertion(capacity_bundle_supported(straight_writes)).

test(serial_metrics_scale_with_budget) :-
    capacity_workload(straight_writes, _D, S0),
    capacity_lower_serial(S0, 1, _, M1),
    capacity_lower_serial(S0, 2, _, M2),
    capacity_lower_serial(S0, 4, _, M4),
    assertion(M1.op_count < M2.op_count),
    assertion(M2.op_count < M4.op_count),
    assertion(M1.lowered_depth < M2.lowered_depth),
    assertion(M2.lowered_depth < M4.lowered_depth),
    assertion(M1.peak_state_cells =:= M2.peak_state_cells).

test(compound_pdl_pending_ticks_before_fetch) :-
    capacity_workload(compound_pdl, _D, S0),
    cir_get_wire(S0, pdl_top, Pdl0),
    assertion(Pdl0 > 0),
    capacity_run_serial_call(S0, 1, S1, _, Split1),
    cir_get_wire(S1, p, P1),
    assertion(P1 =:= 0),   % PDL tick does not advance P
    assertion(Split1.ticks_inside_call =:= 1),
    capacity_oracle_ticks(S0, 1, Ref1, _),
    assertion(capacity_states_equal(S1, Ref1)).

capacity_halted_state(State) :-
    cir_get_wire(State, done, Done),
    cir_get_wire(State, fail, Fail),
    cir_get_wire(State, incomplete, Inc),
    (Done =:= 1 ; Fail =:= 1 ; Inc =:= 1).

:- end_tests(wam_circuit_capacity).
