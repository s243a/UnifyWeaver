% proposed_builtins.pl - SWI definitions of the vector goals proposed in
% docs/proposals/EMBEDDING_STUDENT_PREDICATES_PROPOSAL.md, for the parity
% check only. Nothing in src/ loads this file.

:- module(proposed_builtins, [
    top_k/3,          % +ScoreIdPairs, +K, -Ids   highest first, ties by Id
    param_top_k/5,    % +Ps, +Name, +Vec, +K, -Ids
    param_row/4,      % +Ps, +Name, +Id, -Vec
    param_rows/4,     % +Ps, +Name, +Ids, -Vecs
    attend/4,         % +Vec, +Keys, +Tau, -Weights
    weighted_sum/3,   % +Weights, +Vecs, -Vec
    vec_add/3,
    vec_scale/3,
    l2_normalize/2,
    gram_margin/3     % +Vecs, +Threshold, -X
]).

:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(yall)).
:- use_module('../../src/unifyweaver/targets/declarative_model_builtins').

top_k(SIs, K, Ids) :-
    maplist([S-I, k(NS, I)]>>(NS is -S), SIs, Ks),
    msort(Ks, Sorted),
    length(Top, K),
    append(Top, _, Sorted),
    maplist([k(_, I), I]>>true, Top, Ids).

param_top_k(Ps, Name, V, K, Ids) :-
    memberchk(Name-rows(Rows), Ps),
    findall(S-I, ( member(I-R, Rows), cosine(V, R, S) ), SIs),
    top_k(SIs, K, Ids).

param_row(Ps, Name, Id, V) :-
    memberchk(Name-rows(Rows), Ps),
    (   memberchk(Id-V0, Rows) -> V = V0
    ;   existence_error(param_row(Name), Id)
    ).

param_rows(Ps, Name, Ids, Vs) :-
    maplist(param_row(Ps, Name), Ids, Vs).

attend(V, Keys, Tau, Ws) :-
    maplist({V, Tau}/[K, X]>>( cosine(V, K, S), X is S / Tau ), Keys, Xs),
    logsumexp(Xs, Z),
    maplist({Z}/[X, W]>>(W is exp(X - Z)), Xs, Ws).

vec_add(A, B, C) :- maplist([X, Y, Z]>>(Z is X + Y), A, B, C).

vec_scale(K, A, B) :- maplist({K}/[X, Y]>>(Y is K * X), A, B).

weighted_sum([W | Ws], [V | Vs], S) :-
    vec_scale(W, V, S0),
    foldl([W1, V1, A0, A]>>( vec_scale(W1, V1, T), vec_add(A0, T, A) ),
          Ws, Vs, S0, S).

l2_normalize(V, U) :-
    foldl([X, A0, A]>>(A is A0 + X * X), V, 0.0, SS),
    (   SS > 0 -> true ; domain_error(nonzero_vector, V) ),
    K is 1 / sqrt(SS),
    vec_scale(K, V, U).

gram_margin(Vs, M, X) :-
    findall(E,
            ( nth1(I, Vs, A), nth1(J, Vs, B), I < J,
              cosine(A, B, C), C > M, E is (C - M) ** 2 ),
            Es),
    sum_list(Es, X).
