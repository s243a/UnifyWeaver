% demo_data.pl - seeded synthetic data for the declarative trained model
% demo. No private data: everything is generated from the seed.
%
% The folder tree is a synthetic forest from #4446's generator
% (wam_circuit_ancestry:anc_gen_forest/5). Each folder has a latent
% position; a child's latent is its parent's plus noise, so nearby
% folders have similar latents. A folder gets two distinct, frozen views:
% a title embedding and a contents centroid, each its latent plus
% independent noise. A query's embedding is its true folder's latent plus
% noise. tree_dist/3 is the exact counting spec from #4449.
%
% heldout(H) relabels the last H generated queries as heldout_query/1
% instead of train_query/1. The generated values are the same for every
% H; only the split changes. The default, 0, is the one-step demo's data.

:- module(dm_demo_data, [
    dm_demo_build/2,       % +Seed, +Options
    dm_demo_forest/1       % -Forest
]).

:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(yall)).   % lambdas name their free variables: {X}/[..]>>..
:- use_module('../../src/unifyweaver/targets/wam_circuit_ancestry').

:- dynamic
    query/1, train_query/1, heldout_query/1, folder/1, embedding/2,
    title_embedding/2, content_centroid/2, true_folder/2, forest/1.

%% dm_demo_build(+Seed, +Options) is det.
%  Options: folders(N) (default 15), roots(R) (2), max_depth(D) (3),
%  queries(Q) (24), dim(K) (8), heldout(H) (0, at most Q - 1).
dm_demo_build(Seed, Options) :-
    option_or(folders(N), Options, 15),
    option_or(roots(R), Options, 2),
    option_or(max_depth(D), Options, 3),
    option_or(queries(NQ), Options, 24),
    option_or(dim(K), Options, 8),
    option_or(heldout(NH), Options, 0),
    must_be(nonneg, NH),
    (   NH < NQ -> true ; domain_error(heldout_below_queries(NQ), NH) ),
    retractall(query(_)), retractall(train_query(_)),
    retractall(heldout_query(_)),
    retractall(folder(_)), retractall(embedding(_, _)),
    retractall(title_embedding(_, _)), retractall(content_centroid(_, _)),
    retractall(true_folder(_, _)), retractall(forest(_)),
    anc_gen_forest(N, R, D, Seed, F),
    assertz(forest(F)),
    S0 is Seed * 7919 + 1,
    latents(1, N, K, F, S0, [], Lat, S1),
    foldl(folder_views(K), Lat, S1, S2),
    FirstHeld is NQ - NH + 1,
    queries(1, NQ, FirstHeld, N, K, Lat, S2, _).

option_or(Opt, Options, Default) :-
    (   memberchk(Opt, Options) -> true ; arg(1, Opt, Default) ).

latents(V, N, _, _, S, Acc, Lat, S) :- V > N, !, reverse(Acc, Lat).
latents(V, N, K, F, S0, Acc, Lat, S) :-
    anc_parent(F, V, P),
    (   P =:= 0
    ->  gauss_vec(K, 1.0, S0, X, S1)
    ;   memberchk(P-XP, Acc),
        gauss_vec(K, 0.6, S0, Noise, S1),
        maplist([A, B, C]>>(C is A + B), XP, Noise, X)
    ),
    assertz(folder(V)),
    V1 is V + 1,
    latents(V1, N, K, F, S1, [V-X | Acc], Lat, S).

folder_views(K, V-X, S0, S) :-
    gauss_vec(K, 0.5, S0, NT, S1),
    gauss_vec(K, 0.5, S1, NC, S),
    maplist([A, B, C]>>(C is A + B), X, NT, T),
    maplist([A, B, C]>>(C is A + B), X, NC, Cn),
    assertz(title_embedding(V, T)),
    assertz(content_centroid(V, Cn)).

queries(I, NQ, _, _, _, _, S, S) :- I > NQ, !.
queries(I, NQ, FirstHeld, N, K, Lat, S0, S) :-
    lcg(S0, S1),
    G is 1 + (S1 >> 16) mod N,      % high bits: the low bits cycle
    memberchk(G-X, Lat),
    gauss_vec(K, 0.7, S1, Noise, S2),
    maplist([A, B, C]>>(C is A + B), X, Noise, E),
    format(atom(Q), 'q~w', [I]),
    assertz(query(Q)),
    (   I >= FirstHeld -> assertz(heldout_query(Q)) ; assertz(train_query(Q)) ),
    assertz(embedding(Q, E)), assertz(true_folder(Q, G)),
    I1 is I + 1,
    queries(I1, NQ, FirstHeld, N, K, Lat, S2, S).

% Deterministic pseudo-random numbers (no dependence on SWI's random).
lcg(S0, S) :- S is (1103515245 * S0 + 12345) mod 2147483648.

uniform(S0, U, S) :- lcg(S0, S), U is S / 2147483648.

% Approximately Gaussian: sum of 12 uniforms minus 6, scaled.
gauss(Scale, S0, G, S) :-
    numlist(1, 12, Is),
    foldl([_, A0-T0, A-T]>>( uniform(T0, U, T), A is A0 + U ), Is, 0.0-S0, Sum-S),
    G is Scale * (Sum - 6.0).

gauss_vec(K, Scale, S0, Xs, S) :-
    numlist(1, K, Is),
    foldl({Scale}/[_, Acc0-T0, [G | Acc0]-T]>>gauss(Scale, T0, G, T), Is, []-S0, Rev-S),
    reverse(Rev, Xs).

%% tree_dist(+A, +B, -D): exact, by the counting spec of #4449.
tree_dist(A, B, D) :-
    forest(F),
    anc_spec_dist(F, A, B, D).

%% dm_demo_forest(-F)
dm_demo_forest(F) :- forest(F).
