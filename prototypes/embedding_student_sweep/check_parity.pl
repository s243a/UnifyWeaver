% check_parity.pl - evaluate sweep_spec.pl exactly in SWI on the demo
% fixture and write the inputs and results as JSON for check_parity.py.
%
%   swipl -q -g "parity_fixture:main('parity.json')" -t halt \
%       prototypes/embedding_student_sweep/check_parity.pl
%
% Run from the repository root.

:- module(parity_fixture, [main/1]).

:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(yall)).
:- use_module(library(pairs)).
:- use_module('../../src/unifyweaver/targets/declarative_model_spec').
:- use_module('../../examples/declarative_model_demo/demo_data').
:- use_module(proposed_builtins).
:- add_import_module(parity_fixture, dm_demo_data, start).

% Frozen vectors, unit length as the encoder contract requires.
q_vec(Q, V)         :- embedding(Q, E), l2_normalize(E, V).
title_vec(C, V)     :- title_embedding(C, E), l2_normalize(E, V).
slot_centroid(I, V) :- content_centroid(I, E), l2_normalize(E, V).

lambda(1.0).

% Mean KL plus lambda times the mean key_overlap term.
total(M, Ps, Total, KLs, Pens) :-
    dm_objective(M, Tau, _, _),
    dm_train_queries(M, Qs),
    maplist({M, Ps, Tau}/[Q, K]>>dm_query_kl(M, Ps, Q, Tau, K), Qs, KLs),
    maplist({M, Ps}/[Q, X]>>( M:student_term(Ps, Q, key_overlap, X) ), Qs, Pens),
    length(Qs, N), sum_list(KLs, SK), sum_list(Pens, SP), lambda(Lam),
    Total is SK / N + Lam * SP / N.

main(Out) :-
    dm_demo_build(7, []),
    dm_read_spec('prototypes/embedding_student_sweep/sweep_spec.pl', Cs0),
    % declarative_model_spec.pl knows nonneg and signed only, and rejects
    % the proposed unit_rows. The values used here are unit length, and
    % nothing is updated, so the constraint is replaced for this check.
    maplist([C0, C]>>( C0 == param(attn_val, unit_rows)
                     -> C = param(attn_val, signed) ; C = C0 ), Cs0, Cs),
    dm_instantiate(Cs, parity_fixture, M),
    findall(C, folder(C), Fs),
    % Parameters away from their starting point, so every term is live.
    % Keys are deliberately not unit length; values are.
    findall(I-K, ( member(I, Fs), content_centroid(I, C0), title_embedding(I, T0),
                   maplist([X, Y, Z]>>(Z is X + 0.3 * Y), C0, T0, K) ), KeyRows),
    findall(I-V, ( member(I, Fs), slot_centroid(I, V) ), ValRows),
    Ps = [w_embed-3.0, mix-0.7, attn_key-rows(KeyRows), attn_val-rows(ValRows)],
    dm_train_queries(M, Qs),
    total(M, Ps, Total, KLs, Pens),
    maplist(logit_row(M, Ps), Qs, Logits),
    maplist(slot_row(Ps), Qs, Slots),
    maplist(hop_row(Fs), Qs, Hops),
    maplist(q_vec, Qs, QVs),
    maplist(title_vec, Fs, TVs),
    pairs_values(KeyRows, Keys), pairs_values(ValRows, Vals),
    H = 1.0e-5,
    fd(M, Ps, H, scalar(w_embed), GW),
    fd(M, Ps, H, scalar(mix), GM),
    fd(M, Ps, H, entry(attn_key, 3, 2), GK),
    fd(M, Ps, H, entry(attn_val, 5, 1), GV),
    setup_call_cleanup(open(Out, write, S),
        format(S, '{"folders": ~w, "q": ~w, "title": ~w, "key": ~w, "val": ~w,~n "hops": ~w,~n "w_embed": 3.0, "mix": 0.7, "k": 4, "tau": 1.0, "lam": 1.0, "threshold": 0.9,~n "logits": ~w,~n "slots": ~w, "kl": ~w, "key_overlap": ~w, "total": ~w,~n "fd": {"w_embed": ~w, "mix": ~w, "key_3_2": ~w, "val_5_1": ~w}}~n',
               [Fs, QVs, TVs, Keys, Vals, Hops, Logits, Slots, KLs, Pens, Total, GW, GM, GK, GV]),
        close(S)),
    include([X]>>(X > 0), Pens, NZ), length(NZ, NNZ), length(Qs, NQ),
    format("SWI total ~8f over ~d queries; key_overlap nonzero for ~d~n", [Total, NQ, NNZ]).

logit_row(M, Ps, Q, Ss) :-
    dm_candidate_list(M, Q, Cands),
    dm_scores(M, student_logit(Ps), Q, Cands, Ss).

slot_row(Ps, Q, Slots) :-
    q_vec(Q, Fq),
    param_top_k(Ps, attn_key, Fq, 4, Slots).

hop_row(Fs, Q, Hs) :-
    true_folder(Q, G),
    findall(D, ( member(C, Fs), tree_dist(C, G, D) ), Hs).

fd(M, Ps, H, What, G) :-
    HN is -H,
    bump(Ps, What, H, Pp), bump(Ps, What, HN, Pm),
    total(M, Pp, Lp, _, _), total(M, Pm, Lm, _, _),
    G is (Lp - Lm) / (2 * H).

bump(Ps0, scalar(N), H, Ps) :-
    maplist({N, H}/[K-V0, K-V]>>( K == N -> V is V0 + H ; V = V0 ), Ps0, Ps).
bump(Ps0, entry(N, Row, Col), H, Ps) :-
    maplist({N, Row, Col, H}/[K-V0, K-V]>>(
                K == N
            ->  V0 = rows(R0),
                maplist({Row, Col, H}/[I-X0, I-X]>>(
                            I == Row
                        ->  nth1(Col, X0, E0, Rest), E is E0 + H, nth1(Col, X, E, Rest)
                        ;   X = X0 ), R0, R),
                V = rows(R)
            ;   V = V0 ), Ps0, Ps).
