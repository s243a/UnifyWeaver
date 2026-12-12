:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Prolog side of the 1/2/4/8-tick capacity benchmark. Emits JSONL rows
% for serial_unroll (all workloads) and guarded_bundle_k2 (straight_writes
% only). Optional / manual — not a required CI step.
%
% Usage:
%   swipl -q -g main -t halt scripts/benchmark_wam_circuit_capacity.pl

:- use_module('src/unifyweaver/targets/wam_circuit_ir').
:- use_module('src/unifyweaver/targets/wam_circuit_capacity').
:- use_module('src/unifyweaver/targets/wam_circuit_json').
:- use_module(library(lists)).
:- use_module(library(http/json)).

main :-
    capacity_workload_names(Names),
    capacity_budgets(Budgets),
    forall(member(Name, Names),
           forall(member(B, Budgets),
                  emit_serial_row(Name, B))),
    forall(member(B, Budgets),
           emit_bundle_row(straight_writes, B)),
    halt.

emit_serial_row(Name, B) :-
    capacity_workload(Name, _D, S0),
    capacity_lower_serial(S0, B, _Ops, Metrics),
    Compiled = Metrics.compiled,
    Decls = Metrics.decls,
    cir_eval_compiled(Decls, Compiled, S0, _),   % warmup
    NIters = 3,
    get_time(T0),
    forall(between(1, NIters, _),
           cir_eval_compiled(Decls, Compiled, S0, _)),
    get_time(T1),
    WarmMs is (T1 - T0) * 1000.0 / NIters,
    capacity_run_serial_call(S0, B, _Got, _St, Split),
    row_dict(Name, serial_unroll, prolog, B, Metrics, Split, WarmMs,
             "n/a_serial", Row),
    emit_json_line(Row).

emit_bundle_row(Name, B) :-
    capacity_workload(Name, _D, S0),
    capacity_run_bundle_window(S0, B, _Got, _St, Split),
    Metrics = Split.metrics,
    capacity_run_bundle_window(S0, B, _, _, _),
    NIters = 3,
    get_time(T0),
    forall(between(1, NIters, _),
           capacity_run_bundle_window(S0, B, _, _, _)),
    get_time(T1),
    WarmMs is (T1 - T0) * 1000.0 / NIters,
    row_dict(Name, guarded_bundle_k2, prolog, B, Metrics, Split, WarmMs,
             "k2_multipass_only", Row),
    emit_json_line(Row).

emit_json_line(Row) :-
    with_output_to(string(S0),
                   json_write_dict(current_output, Row, [width(0)])),
    split_string(S0, "\n", " \t", Parts),
    atomics_to_string(Parts, "", Line),
    writeln(Line).

row_dict(Workload, Mode, Backend, Budget, Metrics, Split, WarmMs, BundleNote, Row) :-
    atom_string(Workload, WS),
    atom_string(Mode, MS),
    atom_string(Backend, BS),
    atom_string(BundleNote, BundleS),
    (   get_dict(lower_ms, Metrics, LowerMs0) -> LowerMs = LowerMs0 ; LowerMs = 0 ),
    (   get_dict(backend_compile_ms, Metrics, BComp0) -> BComp = BComp0 ; BComp = 0 ),
    Row = _{
        workload: WS,
        mode: MS,
        backend: BS,
        budget: Budget,
        lowered_depth: Metrics.lowered_depth,
        op_count: Metrics.op_count,
        peak_state_cells_static: Metrics.peak_state_cells,
        lower_ms: LowerMs,
        backend_compile_ms: BComp,
        warm_ms: WarmMs,
        ticks_per_invocation: Split.ticks_per_invocation,
        invocations: Split.invocations,
        total_compiled_ticks: Split.total_compiled_ticks,
        ticks_via_continuation: Split.ticks_via_continuation,
        ticks_via_fallback: Split.ticks_via_fallback,
        bundling: BundleS,
        reference_layers_note: "24 MLP blocks is a reference budget only; no IR-depth-to-layer conversion"
    }.
