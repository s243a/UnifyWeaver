:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Dump the A7 context-gating circuits (wam_circuit_contexts) as JSONL for
% NumPy / JAX backend parity, in the same line shape as the gates dump.
%
% Circuits:
%   all_exhaustive_1x2  - one context, two rule rows, all 256 cell pairs
%   all_CxN             - every context, seeded random rows
%   route_CxN           - routed by the cx_ctx wire, every id in range plus
%                         -1, C and +-2^24 (incomplete, A4)
%   route_empty_3x0     - three contexts and no rows, ids -1..3 and +-2^24
%   pick_C_tT           - the margin pick, every score list in [-2, 2]^C
%                         (C = 1..3) at margins 1 and 2, and the grid ends
%   infer_CxN           - pick + route, random rows and scores
%   infer_penguin, infer_witness - the A7 fixtures
%
% Each assignment carries state0, the Prolog exact evaluator's final state
% (expected) and the reference answer from context_ref/3,
% context_pick_ref/3 (no circuit), or "incomplete".
%
% Usage (from repo root):
%   swipl -q -g main -t halt tests/wam_circuit_contexts_parity_dump.pl > /tmp/contexts.jsonl

:- use_module('../src/unifyweaver/targets/wam_circuit_contexts').
:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../src/unifyweaver/targets/wam_circuit_json').
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(random)).

main :-
    set_random(seed(4521)),
    Out = user_output,
    findall([C1, C2], ( cell(C1), cell(C2) ), Pairs),
    findall(T, ( member(Cells, Pairs), tables([Cells], T) ), Exh),
    all_line(Out, all_exhaustive_1x2, 1, 2, Exh),
    forall(member(C-N, [1-3, 2-2, 3-3, 4-5]),
           ( random_list(C, N, 6, Ts),
             format(atom(Nm), 'all_~wx~w', [C, N]),
             all_line(Out, Nm, C, N, Ts) )),
    forall(member(C-N, [1-2, 2-3, 3-4, 5-2]),
           ( random_list(C, N, 3, Ts),
             format(atom(Nm), 'route_~wx~w', [C, N]),
             route_line(Out, Nm, C, N, Ts) )),
    random_list(3, 0, 1, T0),
    route_line(Out, route_empty_3x0, 3, 0, T0),
    forall(( between(1, 3, C), member(Theta, [1, 2]) ),
           ( findall(Ss, score_list(C, Ss), SLs0),
             grid_ends(C, Ends),
             append(SLs0, Ends, SLs),
             format(atom(Nm), 'pick_~w_t~w', [C, Theta]),
             pick_line(Out, Nm, C, Theta, SLs) )),
    forall(member(C-N, [1-2, 2-3, 4-4]),
           ( findall(T-Ss, ( between(1, 8, _), random_tables(C, N, T),
                             length(Ss, C), maplist([X]>>random_between(-3, 3, X), Ss) ),
                     Cases),
             format(atom(Nm), 'infer_~wx~w', [C, N]),
             infer_line(Out, Nm, C, N, 2, Cases) )),
    penguin(TP),
    infer_line(Out, infer_penguin, 3, 3, 3,
               [TP-[0, 6, 1], TP-[6, 0, 1], TP-[5, 4, 0], TP-[0, 0, 9]]),
    witness(TW),
    infer_line(Out, infer_witness, 3, 2, 2,
               [TW-[0, 5, 0], TW-[5, 0, 0], TW-[1, 1, 1], TW-[0, 0, 4]]),
    halt.

% ---------------------------------------------------------------------
% Inputs
% ---------------------------------------------------------------------

cell(cell(HF, HA, SF, SA)) :-
    member(HF, [0, 1]), member(HA, [0, 1]), member(SF, [0, 1]), member(SA, [0, 1]).

names(_, 0, []) :- !.
names(P, K, Names) :-
    Max is K - 1,
    findall(Nm, ( between(0, Max, I), atomic_list_concat([P, I], Nm) ), Names).

tables(Rows, ctx_tables(Names, Ids, Rows)) :-
    length(Rows, C), Rows = [R0 | _], length(R0, N),
    names(c, C, Names), names(r, N, Ids).

random_tables(C, N, ctx_tables(Names, Ids, Rows)) :-
    length(Rows, C),
    maplist([R]>>( length(R, N), maplist([X]>>random_cell(X), R) ), Rows),
    names(c, C, Names), names(r, N, Ids).

random_cell(cell(HF, HA, SF, SA)) :-
    maplist([B]>>( random_between(0, 3, X), ( X =:= 0 -> B = 1 ; B = 0 ) ),
            [HF, HA, SF, SA]).

random_list(C, N, K, Ts) :-
    findall(T, ( between(1, K, _), random_tables(C, N, T) ), Ts).

score_list(C, Ss) :- length(Ss, C), maplist([X]>>between(-2, 2, X), Ss).

grid_ends(1, [[8388608], [-8388608]]).
grid_ends(2, [[8388608, -8388608], [-8388608, 8388608], [8388608, 8388607]]).
grid_ends(3, [[-8388608, 8388608, 8388607], [8388608, 8388608, -8388608]]).

penguin(T) :-
    cir_context_tables([
        context(real_world, none,
                [rule(birds_fly, soft, true), rule(penguins_dont_fly, hard, false)]),
        context(story, real_world,
                [off(penguins_dont_fly), rule(this_penguin_flies, hard, true)]),
        context(story_without_override, real_world,
                [rule(this_penguin_flies, hard, true)])
    ], T).

witness(T) :-
    cir_context_tables([
        context(real_world, none, [rule(camera_footage, hard, false)]),
        context(said_by_witness, none, [rule(witness_report, hard, true)]),
        context(believed_by_witness, none, [])
    ], T).

% ---------------------------------------------------------------------
% Lines
% ---------------------------------------------------------------------

all_line(Out, Name, C, N, Ts) :-
    cir_context_decls(C, N, Decls),
    cir_lower_context_all(C, N, Ops),
    cir_compile_ops(Decls, Ops, Compiled),
    maplist(all_case(Decls, Compiled, C), Ts, Cases),
    write_line(Out, Name, all, C, Decls, Compiled, Cases).

all_case(Decls, Compiled, C, T, Case) :-
    cir_context_state0(T, [], 0, S0),
    run(Decls, Compiled, S0, S),
    CMax is C - 1,
    findall(A, ( between(0, CMax, Ci), context_ref(T, Ci, Ans), ans_string(Ans, A) ), Ref),
    case(S0, S, Ref, Case).

route_line(Out, Name, C, N, Ts) :-
    cir_context_decls(C, N, Decls),
    cir_lower_context_route(C, N, cx_ctx, Ops),
    cir_compile_ops(Decls, Ops, Compiled),
    findall(Case,
            ( member(T, Ts), route_id(C, Id),
              route_case(Decls, Compiled, C, T, Id, Case) ),
            Cases),
    write_line(Out, Name, route, C, Decls, Compiled, Cases).

% Every id in range, one past each end, and the ends of the wire grid.
route_id(C, Id) :- Lo is -1, between(Lo, C, Id).
route_id(_, 16777216).
route_id(_, -16777216).

route_case(Decls, Compiled, C, T, Id, Case) :-
    cir_context_state0(T, [], Id, S0),
    cir_eval_compiled(Decls, Compiled, S0, S),
    cir_get_status(S, Status),
    (   Id >= 0, Id < C
    ->  Status == ok,
        context_ref(T, Id, Ans), ans_string(Ans, Ref)
    ;   Status == incomplete,
        Ref = "incomplete"
    ),
    case(S0, S, Ref, Case).

pick_line(Out, Name, C, Theta, SLs) :-
    cir_context_decls(C, 0, Decls),
    cir_lower_context_pick(C, Theta, cx_score, Ops),
    cir_compile_ops(Decls, Ops, Compiled),
    names(c, C, Names),
    T = ctx_tables(Names, [], Rows), length(Rows, C), maplist(=([]), Rows),
    maplist(pick_case(Decls, Compiled, T, Theta), SLs, Cases),
    write_line(Out, Name, pick, C, Decls, Compiled, Cases).

pick_case(Decls, Compiled, T, Theta, Ss, Case) :-
    cir_context_state0(T, Ss, 0, S0),
    run(Decls, Compiled, S0, S),
    context_pick_ref(Ss, Theta, Pick),
    pick_string(Pick, Ref),
    case(S0, S, Ref, Case).

infer_line(Out, Name, C, N, Theta, Cases0) :-
    cir_context_decls(C, N, Decls),
    cir_lower_context_infer(C, N, Theta, Ops),
    cir_compile_ops(Decls, Ops, Compiled),
    maplist(infer_case(Decls, Compiled, Theta), Cases0, Cases),
    write_line(Out, Name, infer, C, Decls, Compiled, Cases).

% Reference: the pick, and the routed answer when picked ("unknown/none"
% otherwise: the answer wires stay off and the report is a separate run).
infer_case(Decls, Compiled, Theta, T-Ss, Case) :-
    cir_context_state0(T, Ss, 0, S0),
    run(Decls, Compiled, S0, S),
    context_pick_ref(Ss, Theta, Pick),
    pick_string(Pick, PickS),
    (   Pick = picked(I)
    ->  context_ref(T, I, answer(Truth, _))
    ;   Truth = unknown
    ),
    atom_string(Truth, TruthS),
    case(S0, S, _{pick: PickS, answer: TruthS}, Case).

ans_string(answer(T, B), S) :- format(string(S), '~w/~w', [T, B]).

pick_string(picked(I), S) :- !, format(string(S), 'picked(~w)', [I]).
pick_string(report, "report").

% ---------------------------------------------------------------------
% Shared
% ---------------------------------------------------------------------

run(Decls, Compiled, S0, S) :-
    cir_eval_compiled(Decls, Compiled, S0, S),
    cir_get_status(S, Status),
    (   Status == ok -> true ; throw(error(circuit_status(Status), _)) ).

case(S0, S, Ref, _{state0: S0J, expected: SJ, reference: Ref}) :-
    cir_state_to_json(S0, S0J),
    cir_state_to_json(S, SJ).

write_line(Out, Name, Kind, C, Decls, Compiled, Cases) :-
    cir_decls_to_json(Decls, DeclsJ),
    cir_ops_to_json(Compiled, OpsJ),
    atom_string(Name, NameS),
    atom_string(Kind, KindS),
    length(Compiled, NOps),
    cir_write_json_line(Out, _{ name: NameS, kind: KindS, contexts: C, op_count: NOps,
                                decls: DeclsJ, ops: OpsJ, assignments: Cases }).
