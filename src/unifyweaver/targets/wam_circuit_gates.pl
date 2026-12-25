:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% WAM Circuit IR: three-valued gates on the two-channel encoding (A7).
%
% A gate decides whether a candidate (say, a folder for a bookmark) is
% shown, kept for more work, or pruned. Its inputs are verdicts about a
% stated claim, each on two channels, evidence *for* and evidence
% *against*, as 0/1 bits:
%
%   true    (1,0)  "likely" when the evidence is soft
%   false   (0,1)  "unlikely"
%   unknown (0,0)
%   both    (1,1)  a conflict
%
% Soft verdicts come from a calibrated statistical layer (for example
% "the recorded folder is in the top 10, with more than 95% posterior
% mass"). The calibration runs outside the circuit: in exact mode the
% verdicts arrive as precomputed bits. See the three-valued gating note in
% PyroLogi (proposals/gating) and A7's staged default rule in
% docs/proposals/WAM_CIRCUIT_IR_PROPOSAL.md.
%
% Connectives (Kleene on the two channels; boolean ops on bits):
%   and = (for1 and for2, against1 or against2)
%   or  = (for1 or for2,  against1 and against2)
%   not = swap the channels
% These agree with the A7 quantifier trees: a two-member forall is and,
% a two-member exists is or (the tests check this).
%
% The staged gate (A7, "Defaults as soft implications under hard ones"):
%   P         = H_for or H_against          presence of hard evidence
%   S_for     = (1 - P) * soft_for          reglu, so hard evidence blocks
%   S_against = (1 - P) * soft_against      every soft addition
%   for       = H_for or S_for              readout
%   against   = H_against or S_against
%   show      = for and not against
%   keep      = not (against and not for)   prune only on "against only"
%   hard_conflict = H_for and H_against
%   soft_conflict = S_for and S_against
% A soft verdict never sets a hard wire, and a conflict (hard or soft) is
% kept and flagged rather than pruned. With these wires the gate takes the
% same decisions as the reference gate_ref/6 below, which states them
% without the circuit:
%   hard for only                -> show,  hard
%   hard against only            -> prune, hard
%   hard both                    -> keep,  hard_conflict
%   no hard evidence, then soft:
%     true -> show, false -> prune, unknown -> keep, both -> keep
%   (bases soft, soft, unknown, soft_conflict)
%
% Over a table of N candidates, cir_lower_keep_mask/4 writes each
% candidate's keep bit (kp_i), gates its score with reglu(gs_i, Keep, Score)
% (the gated activation), and sums the kept, shown and conflict counts with
% balanced add trees. Rank on the keep bit first: a pruned candidate's
% gated score is 0, which would otherwise beat a kept negative score.

:- module(wam_circuit_gates, [
    cir_lower_gate_and/7,       % +F1, +A1, +F2, +A2, +F, +A, -Ops
    cir_lower_gate_or/7,        % +F1, +A1, +F2, +A2, +F, +A, -Ops
    cir_lower_gate_not/5,       % +F1, +A1, +F, +A, -Ops
    cir_lower_gate/3,           % +In, +Out, -Ops  (staged hard-then-soft gate)
    cir_gate_decls/1,           % -Decls for one gate (cir_run_gate/3)
    cir_run_gate/3,             % +HardTruth, +SoftTruth, -gate(Action, Basis)
    cir_run_connective/4,       % +and|or|not, +Truth1, +Truth2, -Truth
    cir_keep_mask_decls/2,      % +N, -Decls
    cir_lower_keep_mask/4,      % +N, +KeptOut, +ShownOut, -Ops
    cir_run_keep_mask/4,        % +Rows, -Counts, -KeepBits, -GatedScores
    gate_ref/3,                 % +HardTruth, +SoftTruth, -gate(Action, Basis)
    connective_ref/4            % +and|or|not, +Truth1, +Truth2, -Truth
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(error)).
:- use_module(library(pairs)).
:- use_module(wam_circuit_ir).
:- use_module(wam_circuit_quantifiers, [belnap_code/3, cir_lower_reduce/5]).

% ---------------------------------------------------------------------------
% Scratch wires and checks
% ---------------------------------------------------------------------------

% Scratch wires use the reserved prefix cirg_, which callers may not use
% for their own inputs or outputs (same rule as cirq_ in the quantifiers).
scratch(W) :- gensym(cirg_, W).

check_wires(Ws) :-
    maplist(must_be(atom), Ws),
    (   member(W, Ws), sub_atom(W, 0, _, _, cirg_)
    ->  domain_error(wire_name_without_reserved_prefix_cirg_, W)
    ;   true
    ).

% ---------------------------------------------------------------------------
% Connectives on the two channels
% ---------------------------------------------------------------------------

% Both results are computed into scratch wires before either output is
% written, so an output may alias any input (for example F = A2) without
% the second op reading the first op's new bit.
cir_lower_gate_and(F1, A1, F2, A2, F, A, Ops) :-
    check_wires([F1, A1, F2, A2, F, A]),
    distinct_outputs(F, A),
    staged(and(F1, F2), or(A1, A2), F, A, Ops).

cir_lower_gate_or(F1, A1, F2, A2, F, A, Ops) :-
    check_wires([F1, A1, F2, A2, F, A]),
    distinct_outputs(F, A),
    staged(or(F1, F2), and(A1, A2), F, A, Ops).

staged(EF, EA, F, A, [ boolean(TF, EF), boolean(TA, EA),
                       affine(F, 0, [1 * TF]), affine(A, 0, [1 * TA]) ]) :-
    scratch(TF), scratch(TA).

% not swaps the channels. Copy through scratch wires first, so not works
% in place (F = A1, A = F1) without the second write reading the first.
cir_lower_gate_not(F1, A1, F, A, Ops) :-
    check_wires([F1, A1, F, A]),
    distinct_outputs(F, A),
    scratch(TF), scratch(TA),
    Ops = [ affine(TF, 0, [1 * A1]),
            affine(TA, 0, [1 * F1]),
            affine(F, 0, [1 * TF]),
            affine(A, 0, [1 * TA]) ].

distinct_outputs(F, A) :-
    (   F == A
    ->  domain_error(distinct_for_and_against_wires, F)
    ;   true
    ).

% ---------------------------------------------------------------------------
% The staged gate
% ---------------------------------------------------------------------------

%% cir_lower_gate(+In, +Out, -Ops) is det.
%  In  = gate_in(HFor, HAgainst, SoftFor, SoftAgainst)
%  Out = gate_out(For, Against, Show, Keep, HardConflict, SoftConflict)
%  All wires hold 0/1. Inputs are read only; every output is written once.
cir_lower_gate(gate_in(HF, HA, SF, SA),
               gate_out(F, A, Show, Keep, HC, SC), Ops) :-
    Ins = [HF, HA, SF, SA],
    Outs = [F, A, Show, Keep, HC, SC],
    check_wires(Ins),
    check_wires(Outs),
    (   is_set(Outs) -> true ; domain_error(distinct_gate_outputs, Outs) ),
    (   member(O, Outs), memberchk(O, Ins)
    ->  domain_error(gate_output_not_an_input, O)
    ;   true
    ),
    gate_ops(gate_in(HF, HA, SF, SA), gate_out(F, A, Show, Keep, HC, SC), Ops).

gate_ops(gate_in(HF, HA, SF, SA), gate_out(F, A, Show, Keep, HC, SC), Ops) :-
    scratch(P), scratch(NotP), scratch(GF), scratch(GA),
    Ops = [ boolean(P, or(HF, HA)),
            affine(NotP, 1, [-1 * P]),
            reglu(GF, NotP, SF),            % S_for     = (1 - P) * soft_for
            reglu(GA, NotP, SA),            % S_against = (1 - P) * soft_against
            boolean(F, or(HF, GF)),
            boolean(A, or(HA, GA)),
            boolean(Show, and(F, not(A))),
            boolean(Keep, not(and(A, not(F)))),
            boolean(HC, and(HF, HA)),
            boolean(SC, and(GF, GA)) ].

gate_out_wires([g_for, g_against, g_show, g_keep, g_hard_conflict, g_soft_conflict]).

cir_gate_decls(decls([], Wires)) :-
    gate_out_wires(Outs),
    findall(state_wire(W, grid(0, 1)),
            member(W, [fail, incomplete, h_for, h_against, s_for, s_against | Outs]),
            Wires).

%% cir_run_gate(+HardTruth, +SoftTruth, -Gate) is det.
%  Truths are true, false, unknown or both (belnap_code/3).
cir_run_gate(Hard, Soft, gate(Action, Basis)) :-
    belnap_code(Hard, HF, HA),
    belnap_code(Soft, SF, SA),
    cir_gate_decls(Decls),
    cir_init_state(Decls, S0),
    foldl(set_wire, [h_for-HF, h_against-HA, s_for-SF, s_against-SA], S0, S1),
    gate_out_wires(Outs),
    Out =.. [gate_out | Outs],
    cir_lower_gate(gate_in(h_for, h_against, s_for, s_against), Out, Ops),
    cir_eval(Decls, Ops, S1, S),
    check_ok(S),
    maplist(get_wire(S), [g_show, g_keep, g_hard_conflict, g_soft_conflict, g_for],
            [Show, Keep, HC, SC, F]),
    decode_gate(Show, Keep, HC, SC, HF, HA, F, Action, Basis).

% Action from the show and keep bits; basis from the conflict flags and
% whether hard evidence was present.
decode_gate(Show, Keep, HC, SC, HF, HA, F, Action, Basis) :-
    (   Show =:= 1 -> Action = show
    ;   Keep =:= 1 -> Action = keep
    ;   Action = prune
    ),
    (   HC =:= 1 -> Basis = hard_conflict
    ;   SC =:= 1 -> Basis = soft_conflict
    ;   (HF =:= 1 ; HA =:= 1) -> Basis = hard
    ;   Action == keep, F =:= 0 -> Basis = unknown
    ;   Basis = soft
    ).

%% cir_run_connective(+Op, +T1, +T2, -T) is det.  Op: and, or, not (T2 ignored).
cir_run_connective(Op, T1, T2, T) :-
    must_be(oneof([and, or, not]), Op),
    belnap_code(T1, F1, A1),
    (   Op == not -> F2 = 0, A2 = 0 ; belnap_code(T2, F2, A2) ),
    Decls = decls([], [ state_wire(fail, grid(0, 1)), state_wire(incomplete, grid(0, 1)),
                        state_wire(f1, grid(0, 1)), state_wire(a1, grid(0, 1)),
                        state_wire(f2, grid(0, 1)), state_wire(a2, grid(0, 1)),
                        state_wire(fo, grid(0, 1)), state_wire(ao, grid(0, 1)) ]),
    cir_init_state(Decls, S0),
    foldl(set_wire, [f1-F1, a1-A1, f2-F2, a2-A2], S0, S1),
    (   Op == and -> cir_lower_gate_and(f1, a1, f2, a2, fo, ao, Ops)
    ;   Op == or  -> cir_lower_gate_or(f1, a1, f2, a2, fo, ao, Ops)
    ;   cir_lower_gate_not(f1, a1, fo, ao, Ops)
    ),
    cir_eval(Decls, Ops, S1, S),
    check_ok(S),
    get_wire(S, fo, F), get_wire(S, ao, A),
    once(belnap_code(T, F, A)).

% ---------------------------------------------------------------------------
% Keep mask over a table of candidates
% ---------------------------------------------------------------------------

gate_tables([hf, ha, sf, sa, score]).

%% cir_keep_mask_decls(+N, -Decls)
%  Tables hf, ha, sf, sa (0/1) and score (integers within the exact-mode
%  contract) of N members; wires for the counts, the per-member keep bits
%  kp_0 .. kp_(N-1) and gated scores gs_0 .. gs_(N-1).
cir_keep_mask_decls(N, decls(Tables, Wires)) :-
    check_domain(N),
    Size is max(N, 1),
    findall(state_table(T, size(Size), G),
            ( gate_tables(Ts), member(T, Ts),
              ( T == score -> G = grid(-16777216, 16777216) ; G = grid(0, 1) ) ),
            Tables),
    Max is N - 1,
    findall(state_wire(W, grid(-16777216, 16777216)),
            ( between(0, Max, I), gated_score_wire(I, W) ), ScoreWires),
    findall(state_wire(W, grid(0, 1)),
            ( between(0, Max, I), keep_bit_wire(I, W) ), KeepWires),
    append([ [ state_wire(fail, grid(0, 1)), state_wire(incomplete, grid(0, 1)),
               state_wire(kept, grid(0, 16777216)), state_wire(shown, grid(0, 16777216)),
               state_wire(hard_conflicts, grid(0, 16777216)),
               state_wire(soft_conflicts, grid(0, 16777216)) ],
             KeepWires, ScoreWires ], Wires).

gated_score_wire(I, W) :- atom_concat(gs_, I, W).
keep_bit_wire(I, W) :- atom_concat(kp_, I, W).

% The add trees take at most 2^24 members (the exact-mode integer contract).
check_domain(N) :-
    must_be(nonneg, N),
    (   N =< 16777216
    ->  true
    ;   domain_error(keep_mask_domain_at_most_2_pow_24, N)
    ).

% Names the keep mask reads or writes itself; the caller's count wires may
% not be any of them, nor each other.
reserved_mask_name(W) :-
    memberchk(W, [fail, incomplete, hard_conflicts, soft_conflicts,
                  hf, ha, sf, sa, score]), !.
reserved_mask_name(W) :-
    ( sub_atom(W, 0, 3, After, gs_) ; sub_atom(W, 0, 3, After, kp_) ),
    After > 0,
    sub_atom(W, 3, After, 0, Digits),
    atom_codes(Digits, Cs),
    forall(member(C, Cs), code_type(C, digit)).

check_count_outputs(KeptOut, ShownOut) :-
    check_wires([KeptOut, ShownOut]),
    (   KeptOut == ShownOut
    ->  domain_error(distinct_kept_and_shown_wires, KeptOut)
    ;   true
    ),
    (   member(W, [KeptOut, ShownOut]), reserved_mask_name(W)
    ->  domain_error(count_wire_not_reserved_by_keep_mask, W)
    ;   true
    ).

%% cir_lower_keep_mask(+N, +KeptOut, +ShownOut, -Ops) is det.
%  Per member i: read the four verdict bits, run the staged gate, write
%  gs_i = reglu(Keep_i, score[i]) (relu(Keep) * score, so a pruned
%  candidate's score is 0), and sum the keep and show bits. Conflict counts
%  go to hard_conflicts and soft_conflicts.
cir_lower_keep_mask(N, KeptOut, ShownOut, Ops) :-
    check_domain(N),
    check_count_outputs(KeptOut, ShownOut),
    Max is N - 1,
    findall(K-S-HC-SC-MOps,
            ( between(0, Max, I), member_ops(I, K, S, HC, SC, MOps) ),
            Rows),
    findall(K, member(K-_-_-_-_, Rows), Ks),
    findall(S, member(_-S-_-_-_, Rows), Ss),
    findall(HC, member(_-_-HC-_-_, Rows), HCs),
    findall(SC, member(_-_-_-SC-_, Rows), SCs),
    findall(M, member(_-_-_-_-M, Rows), MemberOps),
    append(MemberOps, MOps),
    cir_lower_reduce(sum, 0, Ks, KeptOut, KOps),
    cir_lower_reduce(sum, 0, Ss, ShownOut, SOps),
    cir_lower_reduce(sum, 0, HCs, hard_conflicts, HOps),
    cir_lower_reduce(sum, 0, SCs, soft_conflicts, COps),
    append([MOps, KOps, SOps, HOps, COps], Ops).

member_ops(I, Keep, Show, HC, SC, Ops) :-
    maplist([_, W]>>scratch(W), [_, _, _, _, _], [HF, HA, SF, SA, Score]),
    maplist([_, W]>>scratch(W), [_, _, _, _, _, _], [F, A, Show, Keep, HC, SC]),
    gated_score_wire(I, GS),
    keep_bit_wire(I, KP),
    gate_ops(gate_in(HF, HA, SF, SA), gate_out(F, A, Show, Keep, HC, SC), GOps),
    append([ [ index_read(HF, hf, I), index_read(HA, ha, I),
               index_read(SF, sf, I), index_read(SA, sa, I),
               index_read(Score, score, I) ],
             GOps,
             [ affine(KP, 0, [1 * Keep]),
               reglu(GS, Keep, Score) ] ], Ops).

%% cir_run_keep_mask(+Rows, -Counts, -KeepBits, -GatedScores) is det.
%  Rows: a list of row(HardTruth, SoftTruth, Score).
%  Counts = counts(Kept, Shown, HardConflicts, SoftConflicts).
cir_run_keep_mask(Rows, counts(Kept, Shown, HC, SC), Keeps, Gated) :-
    length(Rows, N),
    cir_keep_mask_decls(N, Decls),
    cir_init_state(Decls, S0),
    maplist([row(H, _, _), HF, HA]>>belnap_code(H, HF, HA), Rows, HFs, HAs),
    maplist([row(_, T, _), SF, SA]>>belnap_code(T, SF, SA), Rows, SFs, SAs),
    maplist([row(_, _, X), X]>>true, Rows, Scores),
    pad_tables(N, [hf-HFs, ha-HAs, sf-SFs, sa-SAs, score-Scores], S0, S1),
    cir_lower_keep_mask(N, kept, shown, Ops),
    cir_eval(Decls, Ops, S1, S),
    check_ok(S),
    maplist(get_wire(S), [kept, shown, hard_conflicts, soft_conflicts], [Kept, Shown, HC, SC]),
    Max is N - 1,
    findall(K, ( between(0, Max, I), keep_bit_wire(I, W), get_wire(S, W, K) ), Keeps),
    findall(G, ( between(0, Max, I), gated_score_wire(I, W), get_wire(S, W, G) ), Gated).

% An empty domain still declares one-member tables (size 0 is not a
% table); fill them with zeros.
pad_tables(0, Pairs, S0, S) :- !,
    foldl([T-_, Si, So]>>cir_set_table(Si, T, [0], So), Pairs, S0, S).
pad_tables(_, Pairs, S0, S) :-
    foldl([T-Vs, Si, So]>>cir_set_table(Si, T, Vs, So), Pairs, S0, S).

% ---------------------------------------------------------------------------
% Reference semantics (no circuit)
% ---------------------------------------------------------------------------

%% gate_ref(+HardTruth, +SoftTruth, -gate(Action, Basis))
gate_ref(true,    _,       gate(show,  hard)).
gate_ref(false,   _,       gate(prune, hard)).
gate_ref(both,    _,       gate(keep,  hard_conflict)).
gate_ref(unknown, true,    gate(show,  soft)).
gate_ref(unknown, false,   gate(prune, soft)).
gate_ref(unknown, unknown, gate(keep,  unknown)).
gate_ref(unknown, both,    gate(keep,  soft_conflict)).

%% connective_ref(+Op, +T1, +T2, -T): Belnap's four-valued and/or/not.
connective_ref(not, T1, _, T) :- !, not_ref(T1, T).
connective_ref(and, T1, T2, T) :- !, info_ref(T1, F1, A1), info_ref(T2, F2, A2),
    F is min(F1, F2), A is max(A1, A2), info_ref(T, F, A).
connective_ref(or, T1, T2, T) :- info_ref(T1, F1, A1), info_ref(T2, F2, A2),
    F is max(F1, F2), A is min(A1, A2), info_ref(T, F, A).

not_ref(true, false).
not_ref(false, true).
not_ref(unknown, unknown).
not_ref(both, both).

info_ref(true,    1, 0).
info_ref(false,   0, 1).
info_ref(unknown, 0, 0).
info_ref(both,    1, 1).

% ---------------------------------------------------------------------------
% Helpers
% ---------------------------------------------------------------------------

set_wire(W-V, S0, S) :- cir_set_wire(S0, W, V, S).

get_wire(S, W, V) :- cir_get_wire(S, W, V).

check_ok(S) :-
    cir_get_status(S, Status),
    (   Status == ok
    ->  true
    ;   domain_error(circuit_status_ok, Status)
    ).
