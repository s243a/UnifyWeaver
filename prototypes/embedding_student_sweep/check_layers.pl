% check_layers.pl - evaluate layers_spec.pl exactly in SWI on the
% synthetic demo fixture and write inputs and results as JSON for
% check_layers.py.
%
%   swipl -q -g "layers_fixture:main('layers.json')" -t halt \
%       prototypes/embedding_student_sweep/check_layers.pl
%
% Run from the repository root.

:- module(layers_fixture, [main/1]).

:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(yall)).
:- use_module(library(pairs)).
:- use_module('../../src/unifyweaver/targets/declarative_model_spec').
:- use_module('../../examples/declarative_model_demo/demo_data').
:- use_module(proposed_builtins).
:- add_import_module(layers_fixture, dm_demo_data, start).

q_vec(Q, V)     :- embedding(Q, E), l2_normalize(E, V).
title_vec(C, V) :- title_embedding(C, E), l2_normalize(E, V).

lam(key_overlap, 1.0).
lam(gate_margin, 0.1).

% Deterministic synthetic values: Scale * sin(Phase + 1.7 I + 0.9 J).
wave(Scale, Phase, I, J, X) :- X is Scale * sin(Phase + 1.7 * I + 0.9 * J).

wave_vec(N, Scale, Phase, Offset, V) :-
    numlist(1, N, Js),
    maplist({Scale, Phase, Offset}/[J, X]>>( wave(Scale, Phase, 0, J, X0), X is Offset + X0 ), Js, V).

wave_matrix(Rows, Cols, Scale, Phase, M) :-
    numlist(1, Rows, Is), numlist(1, Cols, Js),
    maplist({Js, Scale, Phase}/[I, R]>>maplist({I, Scale, Phase}/[J, X]>>wave(Scale, Phase, I, J, X), Js, R),
            Is, M).

% Centroid of the slot plus a wave, so chosen keys overlap for some queries.
key_rows(Scale, Phase, Rows) :-
    findall(I-K,
            ( folder(I), content_centroid(I, C0), l2_normalize(C0, C), length(C, D),
              numlist(1, D, Js),
              maplist({I, Scale, Phase}/[J, X0, X]>>( wave(Scale, Phase, I, J, W), X is X0 + W ), Js, C, K) ),
            Rows).

params(Ps) :-
    findall(I, folder(I), Slots),
    key_rows(0.03, 0.3, Key1),
    key_rows(0.25, 2.1, Key2),
    findall(I-V, ( member(I, Slots), wave_vec(8, 0.6, I, 0.0, V) ), Val1),
    findall(I-V, ( member(I, Slots), wave_vec(8, 0.5, 2.5 * I, 0.0, V) ), Val2),
    findall(I-B, ( member(I, Slots), wave(2.0, 0.4, I, 0, B) ), GateBias),
    wave_vec(8, 0.2, 0.7, 1.0, Gain1),
    wave_vec(8, 0.2, 1.9, 1.0, Gain2),
    wave_vec(8, 0.1, 3.3, 0.0, Bias2),
    wave_matrix(6, 8, 0.4, 0.2, W1a),  wave_vec(6, 0.1, 4.1, 0.0, B1a),
    wave_matrix(8, 6, 0.4, 1.3, W1b),  wave_vec(8, 0.1, 5.2, 0.0, B1b),
    wave_matrix(4, 8, 0.4, 2.4, Wg2),  wave_matrix(4, 8, 0.4, 3.5, Wl2),
    wave_matrix(8, 4, 0.4, 4.6, Wo2),
    Ps = [w_embed-3.0,
          key1-rows(Key1), val1-rows(Val1), mix1-0.7, gain1-vec(Gain1),
          w1a-matrix(W1a), b1a-vec(B1a), w1b-matrix(W1b), b1b-vec(B1b),
          key2-rows(Key2), val2-rows(Val2), gate_bias2-rows(GateBias),
          mix2-(-0.4), gain2-vec(Gain2), bias2-vec(Bias2),
          wg2-matrix(Wg2), wl2-matrix(Wl2), wo2-matrix(Wo2)].

term_values(M, Ps, Name, Xs) :-
    dm_train_queries(M, Qs),
    maplist(term_value(M, Ps, Name), Qs, Xs).

term_value(M, Ps, Name, Q, X) :- M:student_term(Ps, Q, Name, X).

kl_value(M, Ps, Tau, Q, K) :- dm_query_kl(M, Ps, Q, Tau, K).

total(M, Ps, Total, KLs, Keys, Gates) :-
    dm_objective(M, Tau, _, _),
    dm_train_queries(M, Qs),
    maplist(kl_value(M, Ps, Tau), Qs, KLs),
    term_values(M, Ps, key_overlap, Keys),
    term_values(M, Ps, gate_margin, Gates),
    length(Qs, N),
    sum_list(KLs, SK), sum_list(Keys, S1), sum_list(Gates, S2),
    lam(key_overlap, L1), lam(gate_margin, L2),
    Total is SK / N + L1 * S1 / N + L2 * S2 / N.

logit_row(M, Ps, Q, Ss) :-
    dm_candidate_list(M, Q, Cands),
    dm_scores(M, student_logit(Ps), Q, Cands, Ss).

hop_row(Fs, Q, Hs) :-
    true_folder(Q, G),
    findall(D, ( member(C, Fs), tree_dist(C, G, D) ), Hs).

% Where the gradient is checked: Name, or Name with a 1-based position.
fd_point(w_embed).            fd_point(mix1).            fd_point(mix2).
fd_point(at(key1, 3, 2)).     fd_point(at(val1, 9, 4)).  fd_point(at(gain1, 2)).
fd_point(at(w1a, 2, 3)).      fd_point(at(b1a, 5)).      fd_point(at(w1b, 7, 1)).
fd_point(at(key2, 6, 5)).     fd_point(at(val2, 5, 1)).  fd_point(at(gate_bias2, 4)).
fd_point(at(gain2, 6)).       fd_point(at(bias2, 7)).    fd_point(at(wg2, 3, 8)).
fd_point(at(wl2, 1, 4)).      fd_point(at(wo2, 5, 2)).

fd(M, Ps, H, Point, G) :-
    HN is -H,
    bump(Ps, Point, H, Pp), bump(Ps, Point, HN, Pm),
    total(M, Pp, Lp, _, _, _), total(M, Pm, Lm, _, _, _),
    G is (Lp - Lm) / (2 * H).

bump(Ps0, Point, H, Ps) :-
    (   Point = at(Name, I, J) -> Path = [I, J]
    ;   Point = at(Name, I)    -> Path = [I]
    ;   Name = Point, Path = []
    ),
    select(Name-V0, Ps0, Name-V, Ps), !,
    bump_value(V0, Path, H, V).

bump_value(X0, [], H, X) :- number(X0), !, X is X0 + H.
bump_value(rows(R0), [I | Path], H, rows(R)) :- !,
    select(I-X0, R0, I-X, R), !,
    bump_list(X0, Path, H, X).
bump_value(vec(V0), [I], H, vec(V)) :- !, bump_list(V0, [I], H, V).
bump_value(matrix(M0), [I, J], H, matrix(M)) :- !,
    nth1(I, M0, R0, Rest), bump_list(R0, [J], H, R), nth1(I, M, R, Rest).

bump_list(X0, [], H, X) :- !, X is X0 + H.
bump_list(L0, [J], H, L) :- nth1(J, L0, X0, Rest), X is X0 + H, nth1(J, L, X, Rest).

json_value(X, X) :- number(X), !.
json_value(rows(R), V) :- !, pairs_values(R, V).
json_value(vec(V), V) :- !.
json_value(matrix(M), M).

point_key(at(N, I, J), K) :- !, format(atom(K), '~w[~w,~w]', [N, I, J]).
point_key(at(N, I), K)    :- !, format(atom(K), '~w[~w]', [N, I]).
point_key(N, N).

main(Out) :-
    dm_demo_build(7, []),
    dm_read_spec('prototypes/embedding_student_sweep/layers_spec.pl', Cs),
    dm_instantiate(Cs, layers_fixture, M),
    params(Ps),
    findall(C, folder(C), Fs),
    dm_train_queries(M, Qs),
    total(M, Ps, Total, KLs, Keys, Gates),
    maplist(logit_row(M, Ps), Qs, Logits),
    maplist(hop_row(Fs), Qs, Hops),
    maplist(q_vec, Qs, QVs),
    maplist(title_vec, Fs, TVs),
    findall(K-G, ( fd_point(P), fd(M, Ps, 1.0e-5, P, G), point_key(P, K) ), FDs),
    setup_call_cleanup(open(Out, write, S),
        ( format(S, '{"q": ~w, "title": ~w, "hops": ~w,~n "k": 4, "tau": 1.0, "lam_key": 1.0, "lam_gate": 0.1,~n "params": {', [QVs, TVs, Hops]),
          forall(nth1(I, Ps, N-V0),
                 ( json_value(V0, V), ( I > 1 -> write(S, ', ') ; true ),
                   format(S, '"~w": ~w', [N, V]) )),
          format(S, '},~n "logits": ~w, "kl": ~w, "key_overlap": ~w, "gate_margin": ~w, "total": ~w,~n "fd": {', [Logits, KLs, Keys, Gates, Total]),
          forall(nth1(I, FDs, K-G),
                 ( ( I > 1 -> write(S, ', ') ; true ), format(S, '"~w": ~w', [K, G]) )),
          format(S, '}}~n', []) ),
        close(S)),
    include([X]>>(X > 0), Keys, NZ1), length(NZ1, N1),
    include([X]>>(X > 0), Gates, NZ2), length(NZ2, N2), length(Qs, NQ),
    format("SWI total ~8f over ~d queries; key_overlap nonzero for ~d, gate_margin for ~d~n",
           [Total, NQ, N1, N2]).
