:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Word senses as contexts (A7, #4521): the word "normal" in three fields.
%
%   geometry    "normal" is a vector perpendicular to a surface
%   statistics  "normal" is the Gaussian distribution
%   everyday    "normal" means ordinary, usual, nothing strange
%
% Each field is a context with its own hard and soft rule rows, lowered by
% wam_circuit_contexts (#4539). A classifier reads the surrounding words and
% scores each field; the gate passes the picked field's id (here the sense id
% of "normal") to the rule tables, which stay exact. The training side (the
% classifier and the softmax readout) is in normal_senses_demo.py.
%
% The second half of this file shows the three things the gate could pass,
% each as a small circuit on today's IR ops (affine, boolean, reglu,
% index_read): a sense id (what the demo uses), a Boolean, and an embedding.
% README.md in this folder explains the choice; the tests in
% tests/test_wam_circuit_word_senses.pl check every claim made there.
%
% Usage (from repo root):
%   swipl -q -g dump_tables -t halt examples/wam_circuit_word_senses/normal_senses.pl
%       per-context exact answers for every query, as JSON
%   swipl -q -g infer_file -t halt examples/wam_circuit_word_senses/normal_senses.pl \
%       -- cases.json
%       runs cir_run_context_infer/4 on each {query, scores, theta} case

:- module(normal_senses, [
    fields/1,                   % -[Field]  context order
    query/2,                    % ?Query, ?Text
    query_spec/2,               % +Query, -Spec (cir_context_tables/2 input)
    query_tables/2,             % +Query, -CtxTables
    sense_of_normal/2,          % ?Field, ?SenseId
    gate_pass_id/4,             % +Query, +CtxId, -answer(T, B), -Status
    gate_pass_bool/4,           % +Query, +OnBits, -answer(T, B), -Status
    gate_pass_embedding/6,      % +Emb, +Proto, +Theta, +Gate, -RuleBit, -Status
    dump_tables/0,
    infer_file/0
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(http/json)).
:- use_module('../../src/unifyweaver/targets/wam_circuit_contexts').
:- use_module('../../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../../src/unifyweaver/targets/wam_circuit_quantifiers', [belnap_code/3]).

% ---------------------------------------------------------------------------
% Fields and rule tables
% ---------------------------------------------------------------------------

fields([geometry, statistics, everyday]).

% The sense inventory of "normal": one sense per field, so the sense id
% passed by the gate is the field's id. With many words, a word-by-field
% table (sense_of(Word, Field)) is one more index_read before the rule
% read; gate_pass_id/4 below shows that two-step lookup.
sense_of_normal(geometry,   0).     % normal_perpendicular
sense_of_normal(statistics, 1).     % normal_gaussian
sense_of_normal(everyday,   2).     % normal_ordinary

% query(Name, Text): a conclusion about "normal", asked of every field.
query(perpendicular, 'the normal is at right angles to the surface').
query(in_plane,      'the normal lies in the surface').
query(bell_shaped,   'normal data are bell-shaped around the mean').
query(skewed,        'a normal distribution is skewed').
query(typical,       'normal means close to the usual or average case').
query(acceptable,    'normal means fine, nothing to worry about').

% Rules in each field. Geometry and statistics state definitions (hard);
% everyday usage is a default (soft). "typical" is answered by two fields:
% everyday usage, and statistics, where most of the mass is near the mean.
% A sentence such as "a normal person is about average height" can sit in
% either, and that is the split the classifier should show.
rules(perpendicular, geometry,   [rule(normal_vector_def, hard, true)]).
rules(in_plane,      geometry,   [rule(normal_not_tangent, hard, false)]).
rules(bell_shaped,   statistics, [rule(gaussian_density, hard, true)]).
rules(skewed,        statistics, [rule(gaussian_symmetric, hard, false)]).
rules(typical,       everyday,   [rule(ordinary_usage, soft, true)]).
rules(typical,       statistics, [rule(mass_near_mean, soft, true)]).
rules(acceptable,    everyday,   [rule(normal_is_fine, soft, true)]).

%% query_spec(+Query, -Spec) is det.
query_spec(Q, Spec) :-
    query(Q, _),
    fields(Fs),
    findall(context(F, none, Items),
            ( member(F, Fs), ( rules(Q, F, Items) -> true ; Items = [] ) ),
            Spec).

%% query_tables(+Query, -CtxTables) is det.
query_tables(Q, T) :-
    query_spec(Q, Spec),
    cir_context_tables(Spec, T).

% ---------------------------------------------------------------------------
% JSON for the training demo
% ---------------------------------------------------------------------------

%% dump_tables is det.
%  {"fields": [...], "queries": {Q: {"text", "rule_ids",
%   "answers": [{"truth", "basis", "for", "against"}, ...one per field]}}}
%  Every answer is the exact circuit's (cir_run_context_all/2).
dump_tables :-
    fields(Fs),
    findall(Q-QD,
            ( query(Q, Text),
              query_tables(Q, T),
              T = ctx_tables(_, Ids, _),
              cir_run_context_all(T, Answers),
              maplist(answer_dict, Answers, ADs),
              QD = _{text: Text, rule_ids: Ids, answers: ADs} ),
            Pairs),
    dict_pairs(QDict, _, Pairs),
    json_write_dict(user_output, _{fields: Fs, queries: QDict}, [width(0)]),
    nl.

answer_dict(_-answer(Truth, Basis), _{truth: TS, basis: Basis, for: F, against: A}) :-
    belnap_code(Truth, F, A),
    atom_string(Truth, TS).     % "true", not the JSON literal true

%% infer_file is det.
%  Reads a JSON list of {"query", "scores", "theta"} from the file named
%  after "--" and writes one JSON line per case: {"picked": Field or null,
%  "answers": [{"field", "truth", "basis"}, ...]} from the exact circuit.
infer_file :-
    current_prolog_flag(argv, Argv),
    (   append(_, ['--', File | _], Argv) -> true
    ;   Argv = [File | _] -> true
    ;   domain_error(cases_json_file, Argv)
    ),
    setup_call_cleanup(open(File, read, In),
                       json_read_dict(In, Cases, [value_string_as(atom)]),
                       close(In)),
    forall(member(C, Cases), infer_case(C)).

infer_case(C) :-
    atom_string(Q, C.query),
    query_tables(Q, T),
    cir_run_context_infer(T, C.scores, C.theta, Result),
    (   Result = picked(F, answer(Tr, B))
    ->  atom_string(Tr, TS),
        Out = _{picked: F, answers: [_{field: F, truth: TS, basis: B}]}
    ;   Result = report(As),
        findall(_{field: F, truth: TS, basis: B},
                ( member(F-answer(Tr, B), As), atom_string(Tr, TS) ), ADs),
        Out = _{picked: null, answers: ADs}
    ),
    json_write_dict(user_output, Out, [width(0)]),
    nl.

% ---------------------------------------------------------------------------
% What the gate passes: three circuits on today's IR ops
% ---------------------------------------------------------------------------
%
% Each takes the classifier's decision in a different form and reads the
% "normal" rule tables. All run on the exact evaluator (cir_eval/4).

%% gate_pass_id(+Query, +CtxId, -Answer, -Status) is det.
%  The gate passes an integer id. Two exact lookups: the field id picks the
%  sense of "normal" (index_read on the sense table), and the sense id picks
%  the rule rows (index_read at sense*N + i). This is what
%  cir_lower_context_route/4 does, with the sense table in front. An id out
%  of range is incomplete (A4) and its answer is masked to unknown: the
%  sense read is guarded like the route's own read.
gate_pass_id(Q, CtxId, Ans, Status) :-
    query_tables(Q, T),
    T = ctx_tables(Fs, Ids, _),
    length(Fs, C), length(Ids, N),
    findall(S, ( member(F, Fs), sense_of_normal(F, S) ), SenseTab),
    cir_context_decls(C, N, decls(Tabs0, Wires0)),
    route_masked(Masked),
    findall(state_wire(W, grid(0, 1)), member(W, Masked), MWires),
    append([[state_wire(sense, grid(0, C))], Wires0, MWires], Wires),
    Decls = decls([state_table(sense_of_normal, size(C), grid(0, C)) | Tabs0], Wires),
    cir_context_state0(T, [], CtxId, Sc),
    extend_state(Sc, Decls, S1),
    cir_set_table(S1, sense_of_normal, SenseTab, S0),
    cir_lower_context_route(C, N, sense, RouteOps),
    % The first read needs its own guard: an id out of range reads sense 0
    % (and raises incomplete), which is a valid sense, so the route alone
    % would answer for geometry. Every output is masked by ok0 as well.
    CMax is C - 1,
    route_raw(Raw),
    findall(boolean(M, and(ok0, R)), ( nth0(I, Raw, R), nth0(I, Masked, M) ), MaskOps),
    append([ [ boolean(ok0, and(ge(cx_ctx, 0), le(cx_ctx, CMax))),
               index_read(sense, sense_of_normal, cx_ctx) ],
             RouteOps, MaskOps ], Ops),
    cir_eval(Decls, Ops, S0, S),
    cir_get_status(S, Status),
    read_wires(S, Masked, Ans).

%% gate_pass_bool(+Query, +OnBits, -Answer, -Status) is det.
%  The gate passes Booleans, one bit per field (OnBits, a list of 0/1 in
%  field order). Each field's answer is masked by its bit (boolean and) and
%  the masked answers are pooled (or on each channel). With one bit set,
%  this equals the routed answer: the one-hot form of the id. A single
%  Boolean such as "the technical sense" is OnBits = [1, 1, 0]: it switches
%  geometry and statistics on together, so their rows pool and the answer
%  no longer says which sense was meant.
gate_pass_bool(Q, Bits, Ans, Status) :-
    query_tables(Q, T),
    T = ctx_tables(Fs, Ids, _),
    length(Fs, C), length(Ids, N),
    length(Bits, C),
    cir_context_decls(C, N, decls(Tabs, Wires0)),
    CMax is C - 1,
    findall(state_wire(W, grid(0, 1)),
            ( between(0, CMax, I), atom_concat(on_, I, W) ), BitWires),
    append(Wires0, BitWires, Wires),
    Decls = decls(Tabs, Wires),
    cir_context_state0(T, [], 0, Sc),
    extend_state(Sc, Decls, S1),
    numlist(0, CMax, Ixs),
    foldl([B, I, Sa, Sb]>>( atom_concat(on_, I, W), cir_set_wire(Sa, W, B, Sb) ),
          Bits, Ixs, S1, S0),
    cir_lower_context_all(C, N, AllOps),
    findall(Op,
            ( between(0, CMax, I),
              atom_concat(on_, I, On),
              atomic_list_concat([cx_for_, I], CF), atomic_list_concat([cx_against_, I], CA),
              atomic_list_concat([cx_hard_, I], CH),
              atomic_list_concat([bf_, I], BF), atomic_list_concat([ba_, I], BA),
              atomic_list_concat([bh_, I], BH),
              member(Op, [ boolean(BF, and(On, CF)), boolean(BA, and(On, CA)),
                           boolean(BH, and(On, CH)) ]) ),
            MaskOps),
    findall(W, ( between(0, CMax, I), atomic_list_concat([bf_, I], W) ), BFs),
    findall(W, ( between(0, CMax, I), atomic_list_concat([ba_, I], W) ), BAs),
    findall(W, ( between(0, CMax, I), atomic_list_concat([bh_, I], W) ), BHs),
    or_chain(BFs, rt_for, O1), or_chain(BAs, rt_against, O2), or_chain(BHs, rt_hard, O3),
    append([AllOps, MaskOps, O1, O2, O3], Ops),
    cir_eval(Decls, Ops, S0, S),
    cir_get_status(S, Status),
    cir_get_wire(S, rt_for, F), cir_get_wire(S, rt_against, A),
    cir_get_wire(S, rt_hard, H),
    once(belnap_code(Truth, F, A)),
    (   Truth == unknown -> Basis = none
    ;   H =:= 1 -> Basis = hard
    ;   Basis = soft
    ),
    Ans = answer(Truth, Basis).

or_chain([W], Out, [boolean(Out, or(W, 0))]) :- !.
or_chain([W | Ws], Out, Ops) :-
    or_chain_(Ws, W, Out, Ops).
or_chain_([], Acc, Out, [boolean(Out, or(Acc, 0))]).
or_chain_([W | Ws], Acc, Out, [boolean(Acc1, or(Acc, W)) | Ops]) :-
    gensym(nsx_or_, Acc1),
    or_chain_(Ws, Acc1, Out, Ops).

%% gate_pass_embedding(+Emb, +Proto, +Theta, +Gate, -RuleBit, -Status) is det.
%  The gate passes an embedding: D integer wires e_d (the embedding scaled
%  and rounded onto the exact grid), each gated by a reglu with the 0/1
%  gate wire, which is a gated activation and works today. For a rule to
%  use it, the circuit has to turn the vector into a rule bit: a dot
%  product with a prototype (an affine with integer weights) and a
%  threshold (boolean ge), ANDed with the gate so that a closed gate gives
%  0 whatever Theta is. Every op is supported, but the bit is now derived
%  from a classifier (Proto and Theta, fixed here) rather than stated as a
%  rule: an embedding near the threshold flips it.
gate_pass_embedding(Emb, Proto, Theta, Gate, Bit, Status) :-
    length(Emb, D), length(Proto, D),
    DMax is D - 1,
    findall(W, ( between(0, DMax, I), atom_concat(e_, I, W) ), Es),
    findall(W, ( between(0, DMax, I), atom_concat(ge_, I, W) ), GEs),
    cir_fp32_exact_int_max(M), MinM is -M,
    findall(state_wire(W, grid(MinM, M)), member(W, Es), EWires),
    Decls = decls([], [ state_wire(fail, grid(0, 1)), state_wire(incomplete, grid(0, 1)),
                        state_wire(gate, grid(0, 1)), state_wire(rule_bit, grid(0, 1))
                      | EWires ]),
    cir_init_state(Decls, Si),
    foldl([W, V, Sa, Sb]>>cir_set_wire(Sa, W, V, Sb), Es, Emb, Si, S1),
    cir_set_wire(S1, gate, Gate, S0),
    findall(reglu(G, gate, E), ( nth0(I, Es, E), nth0(I, GEs, G) ), GateOps),
    findall(P * G, ( nth0(I, Proto, P), nth0(I, GEs, G) ), Terms),
    Ops0 = [ affine(score, 0, Terms), boolean(rule_bit, and(gate, ge(score, Theta))) ],
    append(GateOps, Ops0, Ops),
    cir_eval(Decls, Ops, S0, S),
    cir_get_status(S, Status),
    cir_get_wire(S, rule_bit, Bit).

% ---------------------------------------------------------------------------
% Helpers
% ---------------------------------------------------------------------------

route_raw([rt_for, rt_against, rt_hard, rt_hard_conflict, rt_soft_conflict]).
route_masked([id_for, id_against, id_hard, id_hard_conflict, id_soft_conflict]).

read_wires(S, Ws, answer(Truth, Basis)) :-
    maplist(cir_get_wire(S), Ws, [F, A, H, HC, SC]),
    cir_decode_answer(F, A, H, HC, SC, answer(Truth, Basis)).

% extend_state(+CtxState, +Decls, -State): a fresh state for Decls (the
% context decls plus the wires and tables this file adds) holding every
% table and wire of the state that cir_context_state0/4 built.
extend_state(Sc, Decls, S) :-
    cir_init_state(Decls, Si),
    dict_pairs(Sc.tables, _, TPs),
    foldl([K-V, Sa, Sb]>>cir_set_table(Sa, K, V, Sb), TPs, Si, S1),
    dict_pairs(Sc.wires, _, WPs),
    foldl([K-V, Sa, Sb]>>cir_set_wire(Sa, K, V, Sb), WPs, S1, S).
