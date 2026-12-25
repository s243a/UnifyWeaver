:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Dump the table-gate circuits (wam_circuit_count_gate) as JSONL for NumPy,
% JAX and PTX-simulator parity, in the same line shape as the gates dump.
%
% Circuits:
%   verdict_cap4      - one claim, every K and N in -1 .. 6, plus counts at
%                       the ends of the exact grid
%   mask_default_64   - 64 candidates on the default table (cap 2000): both
%                       sides of each threshold at N = 0 .. 2000, malformed
%                       counts and counts above the cap
%   mask_prior_17     - seeded random rows on a second policy, cap 40
%   mask_empty        - no candidates
%
% Each line also carries the canonical policy and the cap, so the reader can
% recompute the reference answers independently. Each assignment carries
% state0, the Prolog evaluator's final state (expected) and the reference
% answer from count_status_ref/3, count_verdict_ref/3 and gate_ref/3 (no
% table, no circuit).
%
% Usage (from repo root):
%   swipl -q -g main -t halt tests/wam_circuit_count_gate_parity_dump.pl > /tmp/count_gate.jsonl

:- use_module('../src/unifyweaver/targets/wam_circuit_count_gate').
:- use_module('../src/unifyweaver/targets/wam_circuit_gates', [gate_ref/3]).
:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../src/unifyweaver/targets/wam_circuit_json').
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(pairs)).
:- use_module(library(random)).

main :-
    set_random(seed(4570)),
    Out = user_output,
    cir_count_table([], 4, T4),
    Max = 16777216, Min is -Max,
    findall(hits(K, N), ( between(-1, 6, K), between(-1, 6, N) ), Small),
    append(Small, [hits(Max, Max), hits(0, Max), hits(Max, 0), hits(Min, Min), hits(Min, Max)],
           Counts),
    verdict_line(Out, verdict_cap4, T4, Counts),
    cir_count_table([], T),
    findall(Rows, boundary_rows(T, Rows), Batches),
    mask_line(Out, mask_default_64, T, 64, Batches),
    cir_count_table([low(1/5), high(3/5), mass(9/10), prior(3, 2)], 40, T2),
    findall(Rows, ( between(1, 4, _), random_rows(17, Rows) ), Randoms),
    mask_line(Out, mask_prior_17, T2, 17, Randoms),
    mask_line(Out, mask_empty, T4, 0, [[]]),
    halt.

% Four neighbours of the two thresholds at 13 trial counts (52 rows), then
% 12 fixed rows: malformed, above the cap, and hard evidence.
boundary_rows(count_table(_, _, Kmins, Kmaxs), Rows) :-
    member(Ns, [ [0, 1, 5, 9, 10, 11, 12, 15, 20, 21, 30, 50, 75],
                 [100, 128, 200, 333, 500, 777, 1000, 1024, 1500, 1777, 1900, 1999, 2000] ]),
    findall(row(unknown, hits(K, N), X),
            ( member(N, Ns), nth0(N, Kmins, A), nth0(N, Kmaxs, B),
              A1 is A - 1, B1 is B + 1, member(K0, [A1, A, B, B1]),
              K is max(0, min(K0, N)), X is (N + K) mod 7 - 3 ),
            Edge),
    append(Edge,
           [ row(unknown, hits(-1, 10), 1), row(unknown, hits(11, 10), 2),
             row(unknown, hits(0, -1), -3), row(unknown, hits(2001, 2000), 4),
             row(unknown, hits(2001, 2001), 5), row(unknown, hits(0, 2001), 6),
             row(unknown, hits(0, 16777216), 7), row(true, hits(0, 2000), 8),
             row(false, hits(2000, 2000), 9), row(both, hits(0, 2000), -1),
             row(false, hits(5, 3), 2), row(true, hits(1, 9999), 3) ], Rows).

random_rows(M, Rows) :-
    length(Rows, M),
    maplist([row(H, hits(K, N), X)]>>
                ( random_member(H, [true, false, unknown, unknown, unknown, both]),
                  random_between(-1, 43, N), random_between(-1, 43, K),
                  random_between(-9, 9, X) ), Rows).

reference(count_table(Policy, Cap, _, _), Counts, Ref) :-
    count_status_ref(Cap, Counts, Status),
    (   Status == ok -> count_verdict_ref(Policy, Counts, Ref) ; Ref = Status ).

verdict_line(Out, Name, Table, Counts) :-
    cir_count_verdict_decls([Table], Decls),
    cir_lower_count_verdict(Table, counts(cg_k, cg_n),
                            verdict(cg_for, cg_against, cg_bad, cg_over), Ops),
    cir_compile_ops(Decls, Ops, Compiled),
    cir_init_state(Decls, S0),
    cir_load_count_tables([Table], S0, S1),
    maplist({Decls, Compiled, Table, S1}/[hits(K, N), Case]>>
                ( cir_set_wire(S1, cg_k, K, S2), cir_set_wire(S2, cg_n, N, S3),
                  reference(Table, hits(K, N), Ref),
                  atom_string(Ref, RefS),
                  case(Decls, Compiled, S3, RefS, Case) ),
            Counts, Cases),
    write_line(Out, Name, verdict, Table, Decls, Compiled, Cases).

mask_line(Out, Name, Table, M, Batches) :-
    cir_count_mask_decls(Table, M, Decls),
    cir_lower_count_keep_mask(Table, M, Ops),
    cir_compile_ops(Decls, Ops, Compiled),
    maplist({Decls, Compiled, Table}/[Rows, Case]>>
                ( cir_count_mask_state0(Table, Rows, S0),
                  mask_reference(Table, Rows, Ref),
                  case(Decls, Compiled, S0, Ref, Case) ),
            Batches, Cases),
    write_line(Out, Name, mask, Table, Decls, Compiled, Cases).

mask_reference(Table, Rows, _{verdicts: VSs, keep: Keeps, gated: Gated, shown: Shown}) :-
    maplist({Table}/[row(H, C, X), VS, K-G, Act]>>
                ( reference(Table, C, V), atom_string(V, VS),
                  soft_truth(V, S), gate_ref(H, S, gate(Act, _)),
                  ( Act == prune -> K = 0 ; K = 1 ),
                  G is K * X ),
            Rows, VSs, KGs, Acts),
    pairs_keys_values(KGs, Keeps, Gated),
    aggregate_all(count, member(show, Acts), Shown).

soft_truth(likely, true).
soft_truth(unlikely, false).
soft_truth(unknown, unknown).
soft_truth(bad, unknown).
soft_truth(incomplete, unknown).

case(Decls, Compiled, S0, Ref, _{state0: S0J, expected: SJ, reference: Ref}) :-
    cir_eval_compiled(Decls, Compiled, S0, S),
    cir_state_to_json(S0, S0J),
    cir_state_to_json(S, SJ).

write_line(Out, Name, Kind, count_table(Policy, Cap, Kmins, Kmaxs), Decls, Compiled, Cases) :-
    Policy = count_policy(LP/LQ, HP/HQ, MP/MQ, prior(A0, B0)),
    cir_decls_to_json(Decls, DeclsJ),
    cir_ops_to_json(Compiled, OpsJ),
    atom_string(Name, NameS),
    atom_string(Kind, KindS),
    length(Compiled, NOps),
    cir_write_json_line(Out, _{ name: NameS, kind: KindS, op_count: NOps,
                                policy: _{low: [LP, LQ], high: [HP, HQ], mass: [MP, MQ],
                                          prior: [A0, B0]},
                                cap: Cap, kmin: Kmins, kmax: Kmaxs,
                                decls: DeclsJ, ops: OpsJ, assignments: Cases }).
