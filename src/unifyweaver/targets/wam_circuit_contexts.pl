:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% WAM Circuit IR: contexts gate which hard rules apply (proposal A7).
%
% A7's design note "Contexts gate which hard rules apply" (#4521) gives
% every context c (a microtheory in Cyc's sense: the real world, a story,
% a reported claim) its own rule tables, runs the staged hard-then-soft
% rule (#4520, lowered in wam_circuit_gates) on them, and keeps each
% context's two channels apart. This module lowers that in exact mode.
%
% Rule rows. A conclusion has N rule rows. Row i of context c is four bits
% of evidence that rule i gives the conclusion in context c: hard for,
% hard against, soft for, soft against (a fired rule, a fact, a default).
% The rows of all C contexts are stacked into four tables of C*N entries,
%   cx_hf, cx_ha, cx_sf, cx_sa,   member i of context c at index c*N + i,
% so the context switches which rule rows are active: a row that is out of
% scope in a context is all zeros there. The bits arrive precomputed (from
% the A7 quantifier circuits, say), as in wam_circuit_gates.
%
% Per context, the hard and soft layers are ORs over the rows (balanced
% max trees), then the staged gate:
%   H_for = OR_i hf[c,i]    H_against = OR_i ha[c,i]
%   S_for = OR_i sf[c,i]    S_against = OR_i sa[c,i]
%   gate_in(H_for, H_against, S_for, S_against) -> (for^c, against^c)
% so within a context nothing changes: hard rules stay hard, the presence
% bit stays Boolean, and a hard contradiction stays visible as both. The
% rows pool evidence: OR on both channels is Belnap's knowledge join, not
% the truth-functional or (one hard row for and one against give both).
%
% Three lowerings:
%   cir_lower_context_all/3    every context, constant indices; outputs
%                              cx_for_c, cx_against_c, cx_hard_c (hard
%                              evidence present), cx_hard_conflict_c and
%                              cx_soft_conflict_c for each c. This is the
%                              "report per context" form, and the one
%                              training uses.
%   cir_lower_context_route/4  one context, picked by an integer id wire:
%                              row i is read at Ctx*N + i (index_read with
%                              a computed index, top-1 routing at the level
%                              of rules). Outputs rt_for, rt_against,
%                              rt_hard, rt_hard_conflict, rt_soft_conflict.
%                              The route first reads cx_score at Ctx, so an
%                              id outside 0..C-1 makes the circuit
%                              incomplete (A4) even with no rows. Rows are
%                              then read at a safe id, ok * Ctx with
%                              ok = [0 =< Ctx =< C-1] (a reglu, so an id as
%                              large as 2^24 is never multiplied by N), and
%                              every output is masked by ok.
%   cir_lower_context_pick/4   the inference pick. cx_score holds the
%                              classifier's integer context scores (logits
%                              on the exact grid). Context c is picked when
%                              it beats every other score by at least the
%                              margin Theta >= 1:
%                                picked_c = AND_{d /= c} (s_c - s_d >= Theta)
%                              With Theta >= 1 at most one c qualifies, so
%                              cx_picked = sum_c picked_c is 0 or 1 and
%                              cx_id = sum_c c * picked_c is the id (0 when
%                              nothing is picked). A tie never picks. One
%                              context is always picked. The cost is C*(C-1)
%                              differences, meant for a handful of contexts.
% cir_lower_context_infer/4 joins pick and route: ans_for and ans_against
% are the routed answer when a context is picked and unknown otherwise.
% The fused circuit is fixed, so on abstention it still reads context 0
% (cx_id = 0) and masks that answer: a masked read, not a skipped route.
% cir_run_context_infer/4 then runs the per-context report only when
% nothing is picked, as A7 says: pick the top context when its margin
% clears the threshold, otherwise run every context and report each one.
%
% The classifier suggests scope, not truth: the scores only choose which
% context's rows are read and never enter the logic as evidence. The
% weighted training readout sum_c pi_c * (for^c, against^c) with
% pi = softmax(logits / tau) belongs to the relaxed (training) mode and is
% not lowered here; in exact mode a context is either read or not.
%
% Inheritance is resolved before the hard layer, at compile time
% (cir_context_tables/2): a context's rows are its parent's, with the
% child's own rule rows replacing the parent's by id (a select by
% specificity) and off(Id) putting a parent rule out of scope. A story
% that turns off "penguins don't fly" and adds "this penguin flies" gets a
% clean true; adding the story fact without the override gives both,
% which stays reserved for hard evidence that conflicts within one
% effective context.
%
% Exact mode: C =< 2^24 and C*N =< 2^24 (ids and table indices), scores in
% [-2^23, 2^23] so that every difference stays on the FP32 integer grid,
% 1 =< Theta =< 2^24.
%
% The reference predicates (context_ref/3, context_pick_ref/3,
% context_infer_ref/4) state the intended answers without the circuit, for
% the tests and the NumPy / JAX parity dump.

:- module(wam_circuit_contexts, [
    cir_context_tables/2,       % +Spec, -ctx_tables(Names, RuleIds, Rows)
    cir_context_decls/3,        % +C, +N, -Decls
    cir_lower_context_all/3,    % +C, +N, -Ops
    cir_lower_context_route/4,  % +C, +N, +CtxWire, -Ops
    cir_lower_context_pick/4,   % +C, +Theta, +ScoreTableC, -Ops
    cir_lower_context_infer/4,  % +C, +N, +Theta, -Ops
    cir_context_state0/4,       % +CtxTables, +Scores, +CtxId, -State0
    cir_run_context_all/2,      % +CtxTables, -[Name-answer(Truth, Basis)]
    cir_run_context_route/3,    % +CtxTables, +CtxIndex, -answer(Truth, Basis)
    cir_run_context_infer/4,    % +CtxTables, +Scores, +Theta, -Result
    cir_decode_answer/6,        % +For, +Against, +Hard, +HC, +SC, -answer(T, B)
    context_ref/3,              % +CtxTables, +CtxIndex, -answer(Truth, Basis)
    context_pick_ref/3,         % +Scores, +Theta, -picked(I) | report
    context_infer_ref/4         % +CtxTables, +Scores, +Theta, -Result
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(error)).
:- use_module(library(pairs)).
:- use_module(wam_circuit_ir).
:- use_module(wam_circuit_quantifiers, [belnap_code/3, cir_lower_reduce/5]).
:- use_module(wam_circuit_gates, [cir_lower_gate/3]).

% ---------------------------------------------------------------------------
% Names and limits
% ---------------------------------------------------------------------------

% Scratch wires use the reserved prefix cirx_ (cirq_ is the quantifiers',
% cirg_ the gates').
scratch(W) :- gensym(cirx_, W).

row_tables([cx_hf, cx_ha, cx_sf, cx_sa]).

score_max(8388608).                     % 2^23

ctx_wire(Base, C, W) :- atomic_list_concat([Base, '_', C], W).

context_out_names(C, [F, A, H, HC, SC]) :-
    maplist([B, W]>>ctx_wire(B, C, W),
            [cx_for, cx_against, cx_hard, cx_hard_conflict, cx_soft_conflict],
            [F, A, H, HC, SC]).

route_out_names([rt_for, rt_against, rt_hard, rt_hard_conflict, rt_soft_conflict]).

check_shape(C, N) :-
    check_contexts(C),
    must_be(nonneg, N),
    cir_fp32_exact_int_max(Max),
    Size is C * N,
    (   Size =< Max
    ->  true
    ;   domain_error(context_tables_at_most_2_pow_24_entries, C * N)
    ).

% C is capped on its own: with N = 0 the tables are empty, but the score
% table and the ids still have C entries.
check_contexts(C) :-
    must_be(positive_integer, C),
    cir_fp32_exact_int_max(Max),
    (   C =< Max
    ->  true
    ;   domain_error(contexts_at_most_2_pow_24, C)
    ).

check_theta(Theta) :-
    must_be(positive_integer, Theta),
    cir_fp32_exact_int_max(Max),
    (   Theta =< Max
    ->  true
    ;   domain_error(context_margin_at_most_2_pow_24, Theta)
    ).

% ---------------------------------------------------------------------------
% Declarations
% ---------------------------------------------------------------------------

%% cir_context_decls(+C, +N, -Decls) is det.
%  The four stacked row tables (C*N entries, one entry when N = 0), the
%  score table (C entries), the context-id input wire cx_ctx, and every
%  output wire the lowerings below write.
cir_context_decls(C, N, decls(Tables, Wires)) :-
    check_shape(C, N),
    Size is max(C * N, 1),
    score_max(SMax), SMin is -SMax,
    cir_fp32_exact_int_max(IMax), IMin is -IMax,
    row_tables(RTs),
    findall(state_table(T, size(Size), grid(0, 1)), member(T, RTs), RowTables),
    Tables = [state_table(cx_score, size(C), grid(SMin, SMax)) | RowTables],
    CMax is C - 1,
    findall(state_wire(W, grid(0, 1)),
            ( between(0, CMax, Ci), context_out_names(Ci, Ws), member(W, Ws) ),
            CtxWires),
    route_out_names(RWs),
    findall(state_wire(W, grid(0, 1)), member(W, RWs), RouteWires),
    append([ [ state_wire(fail, grid(0, 1)),
               state_wire(incomplete, grid(0, 1)),
               state_wire(cx_ctx, grid(IMin, IMax)),
               state_wire(cx_picked, grid(0, 1)),
               state_wire(cx_id, grid(0, CMax)),
               state_wire(ans_for, grid(0, 1)),
               state_wire(ans_against, grid(0, 1)) ],
             CtxWires, RouteWires ], Wires).

% ---------------------------------------------------------------------------
% One context: OR over rows, then the staged gate
% ---------------------------------------------------------------------------

% context_ops(+Reads, +Outs, -Ops): Reads is a list of
% row(HF, HA, SF, SA) wire names already read; Outs the five outputs.
context_ops(Rows, [F, A, H, HC, SC], Ops) :-
    findall(X, member(row(X, _, _, _), Rows), HFs),
    findall(X, member(row(_, X, _, _), Rows), HAs),
    findall(X, member(row(_, _, X, _), Rows), SFs),
    findall(X, member(row(_, _, _, X), Rows), SAs),
    maplist([_, W]>>scratch(W), [_, _, _, _], [HF, HA, SF, SA]),
    cir_lower_reduce(max, 0, HFs, HF, O1),
    cir_lower_reduce(max, 0, HAs, HA, O2),
    cir_lower_reduce(max, 0, SFs, SF, O3),
    cir_lower_reduce(max, 0, SAs, SA, O4),
    scratch(Show), scratch(Keep),
    cir_lower_gate(gate_in(HF, HA, SF, SA), gate_out(F, A, Show, Keep, HC, SC), GOps),
    append([O1, O2, O3, O4, GOps, [boolean(H, or(HF, HA))]], Ops).

% Read row I of the stacked tables at index wire or literal Idx.
read_row(Idx, row(HF, HA, SF, SA), Ops) :-
    maplist([_, W]>>scratch(W), [_, _, _, _], [HF, HA, SF, SA]),
    Ops = [ index_read(HF, cx_hf, Idx), index_read(HA, cx_ha, Idx),
            index_read(SF, cx_sf, Idx), index_read(SA, cx_sa, Idx) ].

%% cir_lower_context_all(+C, +N, -Ops) is det.
cir_lower_context_all(C, N, Ops) :-
    check_shape(C, N),
    CMax is C - 1,
    findall(COps, ( between(0, CMax, Ci), context_all_one(Ci, N, COps) ), Nested),
    append(Nested, Ops).

context_all_one(Ci, N, Ops) :-
    Max is N - 1,
    findall(R-ROps,
            ( between(0, Max, I), Idx is Ci * N + I, read_row(Idx, R, ROps) ),
            Pairs),
    pairs_keys_values(Pairs, Rows, ReadOps0),
    append(ReadOps0, ReadOps),
    context_out_names(Ci, Outs),
    context_ops(Rows, Outs, GOps),
    append(ReadOps, GOps, Ops).

%% cir_lower_context_route(+C, +N, +CtxWire, -Ops) is det.
%  Reads context CtxWire's rows at CtxWire*N + i. The guard read of
%  cx_score at CtxWire makes an out-of-range id incomplete.
cir_lower_context_route(C, N, Ctx, Ops) :-
    check_shape(C, N),
    must_be(atom, Ctx),
    (   sub_atom(Ctx, 0, _, _, cirx_)
    ->  domain_error(wire_name_without_reserved_prefix_cirx_, Ctx)
    ;   true
    ),
    scratch(Guard), scratch(Ok), scratch(Safe),
    CMax is C - 1,
    Max is N - 1,
    findall(R-[affine(Idx, I, [N * Safe]) | ROps],
            ( between(0, Max, I), scratch(Idx), read_row(Idx, R, ROps) ),
            Pairs),
    pairs_keys_values(Pairs, Rows, ReadOps0),
    append(ReadOps0, ReadOps),
    route_out_names(Outs),
    maplist([_, W]>>scratch(W), Outs, Raw),
    context_ops(Rows, Raw, GOps),
    maplist([O, X, boolean(O, and(Ok, X))]>>true, Outs, Raw, MaskOps),
    append([ [ index_read(Guard, cx_score, Ctx),
               boolean(Ok, and(ge(Ctx, 0), le(Ctx, CMax))),
               reglu(Safe, Ok, Ctx) ],
             ReadOps, GOps, MaskOps ], Ops).

%% cir_lower_context_pick(+C, +Theta, +Scores, -Ops) is det.
%  Scores is the score table's name (cx_score in cir_context_decls/3).
%  Writes cx_picked and cx_id.
cir_lower_context_pick(C, Theta, Scores, Ops) :-
    check_contexts(C),
    check_theta(Theta),
    must_be(atom, Scores),
    CMax is C - 1,
    findall(S-index_read(S, Scores, Ci), ( between(0, CMax, Ci), scratch(S) ), SPairs),
    pairs_keys_values(SPairs, Ss, ReadOps),
    findall(P-TW-POps,
            ( nth0(Ci, Ss, Sc), pick_one(Ci, Sc, Ss, Theta, P, TW, POps) ),
            Picks),
    findall(P, member(P-_-_, Picks), Ps),
    findall(TW, member(_-TW-_, Picks), TWs),
    findall(O, member(_-_-O, Picks), POps0),
    append(POps0, POps),
    cir_lower_reduce(sum, 0, Ps, cx_picked, SumP),
    cir_lower_reduce(sum, 0, TWs, cx_id, SumId),
    append([ReadOps, POps, SumP, SumId], Ops).

% picked_c = min over d /= c of [s_c - s_d >= Theta]; with one context it
% is the constant 1 (the min tree's identity). TW = c * picked_c.
pick_one(Ci, Sc, Ss, Theta, P, TW, Ops) :-
    findall(B-[affine(D, 0, [1 * Sc, -1 * Sd]), boolean(B, ge(D, Theta))],
            ( nth0(Di, Ss, Sd), Di =\= Ci, scratch(D), scratch(B) ),
            Pairs),
    pairs_keys_values(Pairs, Bs, BOps0),
    append(BOps0, BOps),
    scratch(P), scratch(TW),
    cir_lower_reduce(min, 1, Bs, P, MOps),
    append([BOps, MOps, [affine(TW, 0, [Ci * P])]], Ops).

%% cir_lower_context_infer(+C, +N, +Theta, -Ops) is det.
%  Pick, route on cx_id, and gate the routed answer on cx_picked.
cir_lower_context_infer(C, N, Theta, Ops) :-
    cir_lower_context_pick(C, Theta, cx_score, PickOps),
    cir_lower_context_route(C, N, cx_id, RouteOps),
    append([ PickOps, RouteOps,
             [ boolean(ans_for, and(cx_picked, rt_for)),
               boolean(ans_against, and(cx_picked, rt_against)) ] ], Ops).

% ---------------------------------------------------------------------------
% Inheritance, resolved at compile time
% ---------------------------------------------------------------------------

%% cir_context_tables(+Spec, -ctx_tables(Names, RuleIds, Rows)) is det.
%  Spec is a list of context(Name, Parent, Items), Parent = none or the
%  name of an earlier context. Items:
%    rule(Id, hard|soft, Truth)   Truth in true, false, both, unknown;
%                                 replaces an inherited rule with that Id
%    off(Id)                      puts an inherited rule out of scope
%  Names keeps the order of Spec (context c is the c-th). RuleIds is the
%  sorted union of the rule ids in any effective context; row i of every
%  context is rule RuleIds[i] (all zeros where it is out of scope). Rows
%  is a list of C lists of N cell(HF, HA, SF, SA).
cir_context_tables(Spec, ctx_tables(Names, Ids, Rows)) :-
    must_be(list, Spec),
    (   Spec == [] -> domain_error(at_least_one_context, Spec) ; true ),
    foldl(resolve_context, Spec, []-[], Effs-Names0),
    reverse(Effs, EffsR), reverse(Names0, Names),
    findall(Id, ( member(E, EffsR), member(Id-_, E) ), Ids0),
    sort(Ids0, Ids),
    maplist(effective_row(Ids), EffsR, Rows).

resolve_context(context(Name, Parent, Items), Effs0-Names0, [Eff | Effs0]-[Name | Names0]) :- !,
    must_be(atom, Name),
    (   memberchk(Name, Names0) -> domain_error(unique_context_name, Name) ; true ),
    must_be(list, Items),
    (   Parent == none
    ->  Base = []
    ;   must_be(atom, Parent),
        (   nth0(PI, Names0, Parent)
        ->  nth0(PI, Effs0, Base)
        ;   existence_error(earlier_parent_context, Parent)
        )
    ),
    foldl(apply_item(Name), Items, Base, Eff0),
    keysort(Eff0, Eff).
resolve_context(Bad, _, _) :-
    domain_error(context_spec, Bad).

apply_item(_, rule(Id, Kind, Truth), E0, [Id-rule(Kind, Truth) | E1]) :- !,
    must_be(atomic, Id),
    must_be(oneof([hard, soft]), Kind),
    must_be(oneof([true, false, both, unknown]), Truth),
    exclude([K-_]>>(K == Id), E0, E1).
apply_item(Ctx, off(Id), E0, E1) :- !,
    must_be(atomic, Id),
    (   memberchk(Id-_, E0)
    ->  exclude([K-_]>>(K == Id), E0, E1)
    ;   existence_error(inherited_rule_to_turn_off(Ctx), Id)
    ).
apply_item(Ctx, Bad, _, _) :-
    domain_error(context_item(Ctx), Bad).

effective_row(Ids, Eff, Cells) :-
    maplist(rule_cell(Eff), Ids, Cells).

rule_cell(Eff, Id, Cell) :-
    (   memberchk(Id-rule(Kind, Truth), Eff)
    ->  belnap_code(Truth, F, A),
        (   Kind == hard -> Cell = cell(F, A, 0, 0) ; Cell = cell(0, 0, F, A) )
    ;   Cell = cell(0, 0, 0, 0)
    ).

% ---------------------------------------------------------------------------
% Runners
% ---------------------------------------------------------------------------

ctx_shape(ctx_tables(Names, Ids, _), C, N) :-
    must_be(list, Names), must_be(list, Ids),
    length(Names, C), length(Ids, N).

%% cir_context_state0(+CtxTables, +Scores, +CtxId, -State0) is det.
%  Scores: C integers (or [] for all zeros); CtxId: the cx_ctx input.
cir_context_state0(T, Scores, CtxId, S0) :-
    T = ctx_tables(_, _, Rows),
    ctx_shape(T, C, N),
    cir_context_decls(C, N, Decls),
    cir_init_state(Decls, Si),
    (   Scores == [] -> length(Sc, C), maplist(=(0), Sc) ; Sc = Scores ),
    (   length(Sc, C) -> true ; domain_error(one_score_per_context, Sc) ),
    cir_set_table(Si, cx_score, Sc, S1),
    check_rows(C, N, Rows),
    append(Rows, Cells),
    (   Cells == []
    ->  Cs = [cell(0, 0, 0, 0)]
    ;   Cs = Cells
    ),
    maplist([cell(X, _, _, _), X]>>true, Cs, HFs),
    maplist([cell(_, X, _, _), X]>>true, Cs, HAs),
    maplist([cell(_, _, X, _), X]>>true, Cs, SFs),
    maplist([cell(_, _, _, X), X]>>true, Cs, SAs),
    foldl([Tab-Vs, Sa, Sb]>>cir_set_table(Sa, Tab, Vs, Sb),
          [cx_hf-HFs, cx_ha-HAs, cx_sf-SFs, cx_sa-SAs], S1, S2),
    cir_set_wire(S2, cx_ctx, CtxId, S0).

% Exactly C rows of N cells, each cell four 0/1 bits: a flattened size
% check alone would let one context's cells land in another's.
check_rows(C, N, Rows) :-
    must_be(list, Rows),
    (   length(Rows, C) -> true ; domain_error(context_rows(C), Rows) ),
    forall(member(R, Rows),
           (   is_list(R), length(R, N)
           ->  forall(member(Cell, R), check_cell(Cell))
           ;   domain_error(rule_rows_per_context(N), R)
           )).

check_cell(Cell) :-
    (   Cell = cell(A, B, X, Y),
        forall(member(V, [A, B, X, Y]), ( integer(V), between(0, 1, V) ))
    ->  true
    ;   domain_error(rule_row_cell, Cell)
    ).

%% cir_run_context_all(+CtxTables, -Answers) is det.
cir_run_context_all(T, Answers) :-
    T = ctx_tables(Names, _, _),
    ctx_shape(T, C, N),
    cir_context_decls(C, N, Decls),
    cir_context_state0(T, [], 0, S0),
    cir_lower_context_all(C, N, Ops),
    cir_eval(Decls, Ops, S0, S),
    check_ok(S),
    CMax is C - 1,
    findall(Name-Ans,
            ( between(0, CMax, Ci), nth0(Ci, Names, Name),
              context_out_names(Ci, Outs),
              maplist(cir_get_wire(S), Outs, [F, A, H, HC, SC]),
              cir_decode_answer(F, A, H, HC, SC, Ans) ),
            Answers).

%% cir_run_context_route(+CtxTables, +CtxIndex, -Answer) is det.
cir_run_context_route(T, CtxId, Ans) :-
    ctx_shape(T, C, N),
    cir_context_decls(C, N, Decls),
    cir_context_state0(T, [], CtxId, S0),
    cir_lower_context_route(C, N, cx_ctx, Ops),
    cir_eval(Decls, Ops, S0, S),
    check_ok(S),
    route_out_names(Outs),
    maplist(cir_get_wire(S), Outs, [F, A, H, HC, SC]),
    cir_decode_answer(F, A, H, HC, SC, Ans).

%% cir_run_context_infer(+CtxTables, +Scores, +Theta, -Result) is det.
%  Result = picked(Name, Answer) when a context clears the margin, else
%  report([Name-Answer, ...]) from the per-context circuit.
cir_run_context_infer(T, Scores, Theta, Result) :-
    T = ctx_tables(Names, _, _),
    ctx_shape(T, C, N),
    cir_context_decls(C, N, Decls),
    cir_context_state0(T, Scores, 0, S0),
    cir_lower_context_infer(C, N, Theta, Ops),
    cir_eval(Decls, Ops, S0, S),
    check_ok(S),
    cir_get_wire(S, cx_picked, Picked),
    (   Picked =:= 1
    ->  cir_get_wire(S, cx_id, Id),
        nth0(Id, Names, Name),
        route_out_names(Outs),
        maplist(cir_get_wire(S), Outs, [F, A, H, HC, SC]),
        cir_decode_answer(F, A, H, HC, SC, Ans),
        Result = picked(Name, Ans)
    ;   cir_run_context_all(T, Answers),
        Result = report(Answers)
    ).

%% cir_decode_answer(+For, +Against, +Hard, +HC, +SC, -answer(Truth, Basis))
%  Basis: hard_conflict, hard, soft_conflict, soft or none (no evidence).
cir_decode_answer(F, A, H, HC, SC, answer(Truth, Basis)) :-
    once(belnap_code(Truth, F, A)),
    (   HC =:= 1 -> Basis = hard_conflict
    ;   H =:= 1  -> Basis = hard
    ;   SC =:= 1 -> Basis = soft_conflict
    ;   Truth == unknown -> Basis = none
    ;   Basis = soft
    ).

check_ok(S) :-
    cir_get_status(S, Status),
    (   Status == ok
    ->  true
    ;   domain_error(circuit_status_ok, Status)
    ).

% ---------------------------------------------------------------------------
% Reference semantics (no circuit)
% ---------------------------------------------------------------------------

%% context_ref(+CtxTables, +CtxIndex, -answer(Truth, Basis))
%  Hard evidence decides when there is any; otherwise the soft rows do.
context_ref(ctx_tables(_, _, Rows), Ci, answer(Truth, Basis)) :-
    nth0(Ci, Rows, Cells),
    told(Cells, [cell(F, _, _, _), F]>>true, HT),
    told(Cells, [cell(_, A, _, _), A]>>true, HAg),
    told(Cells, [cell(_, _, F, _), F]>>true, ST),
    told(Cells, [cell(_, _, _, A), A]>>true, SAg),
    (   HT == yes, HAg == yes -> Truth = both, Basis = hard_conflict
    ;   HT == yes             -> Truth = true, Basis = hard
    ;   HAg == yes            -> Truth = false, Basis = hard
    ;   ST == yes, SAg == yes -> Truth = both, Basis = soft_conflict
    ;   ST == yes             -> Truth = true, Basis = soft
    ;   SAg == yes            -> Truth = false, Basis = soft
    ;   Truth = unknown, Basis = none
    ).

% told(+Cells, :Bit, -yes|no): some row has that bit set.
told(Cells, Bit, YN) :-
    (   member(Cell, Cells), call(Bit, Cell, 1) -> YN = yes ; YN = no ).

%% context_pick_ref(+Scores, +Theta, -Pick)
%  Pick = picked(I) when the highest score is unique and leads the next
%  highest by at least Theta (one context is always picked), else report.
context_pick_ref([_], _, picked(0)) :- !.
context_pick_ref(Scores, Theta, Pick) :-
    max_list(Scores, Top),
    findall(I, nth0(I, Scores, Top), Tops),
    (   Tops = [I]
    ->  nth0(I, Scores, _, Rest),
        max_list(Rest, Second),
        (   Top - Second >= Theta -> Pick = picked(I) ; Pick = report )
    ;   Pick = report
    ).

%% context_infer_ref(+CtxTables, +Scores, +Theta, -Result)
context_infer_ref(T, Scores, Theta, Result) :-
    T = ctx_tables(Names, _, _),
    context_pick_ref(Scores, Theta, Pick),
    (   Pick = picked(I)
    ->  nth0(I, Names, Name),
        context_ref(T, I, Ans),
        Result = picked(Name, Ans)
    ;   findall(Name-Ans, ( nth0(I, Names, Name), context_ref(T, I, Ans) ), As),
        Result = report(As)
    ).
