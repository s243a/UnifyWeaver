:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Dump the A7 gate circuits (wam_circuit_gates) as JSONL for NumPy / JAX
% backend parity, in the same line shape as the quantifier dump.
%
% Circuits:
%   connective_and / _or / _not - two-channel connectives, all 16 (or 4)
%                                 Belnap inputs
%   gate                        - the staged hard-then-soft gate, all 16
%                                 hard/soft pairs
%   mask_empty                  - the keep mask on an empty table
%   mask_all_pairs              - one table holding all 16 pairs, with
%                                 zero and negative scores
%   mask_random_N               - seeded random tables (N = 3, 17, 64)
%
% Each assignment carries state0, the Prolog exact evaluator's final state
% (expected), and the reference answer from gate_ref/3 or connective_ref/4
% (no circuit) for the decoded outputs.
%
% Usage (from repo root):
%   swipl -q -g main -t halt tests/wam_circuit_gates_parity_dump.pl > /tmp/gates.jsonl

:- use_module('../src/unifyweaver/targets/wam_circuit_gates').
:- use_module('../src/unifyweaver/targets/wam_circuit_quantifiers', [belnap_code/3]).
:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../src/unifyweaver/targets/wam_circuit_json').
:- use_module(library(lists)).
:- use_module(library(apply)).

truths([true, false, unknown, both]).

main :-
    set_random(seed(4536)),
    Out = user_output,
    forall(member(Op, [and, or, not]), connective_line(Out, Op)),
    gate_line(Out),
    truths(Ts),
    findall(row(H, S, X),
            ( nth0(I, Ts, H), nth0(J, Ts, S), X is (I * 4 + J) mod 5 - 2 ),
            AllPairs),
    mask_line(Out, mask_empty, [[]]),
    mask_line(Out, mask_all_pairs, [AllPairs]),
    forall(member(N, [3, 17, 64]),
           ( findall(Rows, ( between(1, 4, _), random_rows(N, Rows) ), RowsList),
             format(atom(Name), 'mask_random_~w', [N]),
             mask_line(Out, Name, RowsList) )),
    halt.

random_rows(N, Rows) :-
    truths(Ts),
    length(Rows, N),
    maplist([row(H, S, X)]>>( random_member(H, Ts), random_member(S, Ts),
                              random_between(-9, 9, X) ), Rows).

% ---------------------------------------------------------------------
% Connectives
% ---------------------------------------------------------------------

connective_line(Out, Op) :-
    findall(state_wire(W, grid(0, 1)),
            member(W, [fail, incomplete, f1, a1, f2, a2, fo, ao]), Ws),
    Decls = decls([], Ws),
    (   Op == and -> cir_lower_gate_and(f1, a1, f2, a2, fo, ao, Ops)
    ;   Op == or  -> cir_lower_gate_or(f1, a1, f2, a2, fo, ao, Ops)
    ;   cir_lower_gate_not(f1, a1, fo, ao, Ops)
    ),
    cir_compile_ops(Decls, Ops, Compiled),
    truths(Ts),
    (   Op == not
    ->  findall(T1-unknown, member(T1, Ts), Pairs)
    ;   findall(T1-T2, ( member(T1, Ts), member(T2, Ts) ), Pairs)
    ),
    maplist(connective_case(Op, Decls, Compiled), Pairs, Cases),
    atom_concat(connective_, Op, Name),
    write_line(Out, Name, connective, Decls, Compiled, Cases).

connective_case(Op, Decls, Compiled, T1-T2, Case) :-
    belnap_code(T1, F1, A1),
    belnap_code(T2, F2, A2),
    cir_init_state(Decls, S0a),
    foldl(set_wire, [f1-F1, a1-A1, f2-F2, a2-A2], S0a, S0),
    run(Decls, Compiled, S0, S),
    connective_ref(Op, T1, T2, Ref),
    term_string(Ref, RefS),
    case(S0, S, RefS, Case).

% ---------------------------------------------------------------------
% Gate
% ---------------------------------------------------------------------

gate_line(Out) :-
    cir_gate_decls(Decls),
    cir_lower_gate(gate_in(h_for, h_against, s_for, s_against),
                   gate_out(g_for, g_against, g_show, g_keep,
                            g_hard_conflict, g_soft_conflict), Ops),
    cir_compile_ops(Decls, Ops, Compiled),
    truths(Ts),
    findall(H-S, ( member(H, Ts), member(S, Ts) ), Pairs),
    maplist(gate_case(Decls, Compiled), Pairs, Cases),
    write_line(Out, gate, gate, Decls, Compiled, Cases).

gate_case(Decls, Compiled, H-S, Case) :-
    belnap_code(H, HF, HA),
    belnap_code(S, SF, SA),
    cir_init_state(Decls, S0a),
    foldl(set_wire, [h_for-HF, h_against-HA, s_for-SF, s_against-SA], S0a, S0),
    run(Decls, Compiled, S0, Sx),
    gate_ref(H, S, gate(Action, Basis)),
    format(string(RefS), '~w/~w', [Action, Basis]),
    case(S0, Sx, RefS, Case).

% ---------------------------------------------------------------------
% Keep mask
% ---------------------------------------------------------------------

mask_line(Out, Name, RowsList) :-
    RowsList = [Rows0 | _],
    length(Rows0, N),
    cir_keep_mask_decls(N, Decls),
    cir_lower_keep_mask(N, kept, shown, Ops),
    cir_compile_ops(Decls, Ops, Compiled),
    maplist(mask_case(N, Decls, Compiled), RowsList, Cases),
    write_line(Out, Name, keep_mask, Decls, Compiled, Cases).

mask_case(N, Decls, Compiled, Rows, Case) :-
    cir_init_state(Decls, S0a),
    maplist([row(H, _, _), HF, HA]>>belnap_code(H, HF, HA), Rows, HFs, HAs),
    maplist([row(_, T, _), SF, SA]>>belnap_code(T, SF, SA), Rows, SFs, SAs),
    maplist([row(_, _, X), X]>>true, Rows, Scores),
    (   N =:= 0
    ->  foldl([T, Si, So]>>cir_set_table(Si, T, [0], So),
              [hf, ha, sf, sa, score], S0a, S0)
    ;   foldl([T-Vs, Si, So]>>cir_set_table(Si, T, Vs, So),
              [hf-HFs, ha-HAs, sf-SFs, sa-SAs, score-Scores], S0a, S0)
    ),
    run(Decls, Compiled, S0, S),
    maplist([row(H, T, _), A-B]>>gate_ref(H, T, gate(A, B)), Rows, Refs),
    aggregate_all(count, ( member(A0-_, Refs), A0 \== prune ), Kept),
    aggregate_all(count, member(show-_, Refs), Shown),
    aggregate_all(count, member(_-hard_conflict, Refs), HC),
    aggregate_all(count, member(_-soft_conflict, Refs), SC),
    maplist([A1-_, K]>>( A1 == prune -> K = 0 ; K = 1 ), Refs, Keeps),
    maplist([row(_, _, X), A2-_, G]>>( A2 == prune -> G = 0 ; G = X ), Rows, Refs, Gated),
    Ref = _{kept: Kept, shown: Shown, hard_conflicts: HC, soft_conflicts: SC,
            keep: Keeps, gated: Gated},
    case(S0, S, Ref, Case).

% ---------------------------------------------------------------------
% Shared
% ---------------------------------------------------------------------

set_wire(W-V, S0, S) :- cir_set_wire(S0, W, V, S).

run(Decls, Compiled, S0, S) :-
    cir_eval_compiled(Decls, Compiled, S0, S),
    cir_get_status(S, Status),
    (   Status == ok -> true ; throw(error(circuit_status(Status), _)) ).

case(S0, S, Ref, _{state0: S0J, expected: SJ, reference: Ref}) :-
    cir_state_to_json(S0, S0J),
    cir_state_to_json(S, SJ).

write_line(Out, Name, Kind, Decls, Compiled, Cases) :-
    cir_decls_to_json(Decls, DeclsJ),
    cir_ops_to_json(Compiled, OpsJ),
    atom_string(Name, NameS),
    atom_string(Kind, KindS),
    length(Compiled, NOps),
    cir_write_json_line(Out, _{ name: NameS, kind: KindS, op_count: NOps,
                                decls: DeclsJ, ops: OpsJ, assignments: Cases }).
