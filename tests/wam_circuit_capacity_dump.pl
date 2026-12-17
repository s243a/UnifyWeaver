:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Dump 1/2/4/8-tick serial-unroll capacity cases as JSONL for backend
% parity (NumPy / JAX / Handwired JS). Optional / local — not required CI.
%
% Usage (from repo root):
%   swipl -q -g main -t halt tests/wam_circuit_capacity_dump.pl > /tmp/capacity.jsonl

:- use_module('../src/unifyweaver/targets/wam_circuit_capacity').
:- use_module('../src/unifyweaver/targets/wam_circuit_json').
:- use_module(library(lists)).

main :-
    dump_all(user_output),
    halt.

dump_all(Stream) :-
    capacity_workload_names(Names),
    capacity_budgets(Budgets),
    forall(member(Name, Names),
           forall(member(B, Budgets),
                  (   capacity_workload(Name, _Decls, S0),
                      format(atom(CaseName), '~w_serial_~w', [Name, B]),
                      capacity_export_serial_case(CaseName, S0, B, Case),
                      cir_write_json_line(Stream, Case)
                  ))),
    % Early-halt + guard-reject seeds (parity edge cases).
    capacity_workload(straight_writes_early_halt, _, SE),
    forall(member(B, Budgets),
           (   format(atom(EN), 'early_halt_serial_~w', [B]),
               capacity_export_serial_case(EN, SE, B, CaseE),
               cir_write_json_line(Stream, CaseE)
           )),
    capacity_workload(straight_writes_guard_reject, _, SG),
    capacity_export_serial_case('guard_reject_serial_1', SG, 1, CaseG),
    cir_write_json_line(Stream, CaseG).
