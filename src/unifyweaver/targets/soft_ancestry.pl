% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% soft_ancestry.pl - exact reference for soft ancestry: a probability
% distribution over nodes, applied to the exact ancestor-indicator rows.
%
% Keys and values are kept separate. A resolver (attention over node
% keys) gives probabilities p over nodes; the values are the exact 0/1
% ancestor-indicator rows M[v] (#4449). Nothing here learns or encodes
% the chains: they come from the forest.
%
% Columns: 0 is NONE, the virtual super-root, and 1..N are the nodes.
% M[v] has a 1 at v, at each ancestor of v, and at NONE (v >= 1). Then
%
%     |M[a] - M[b]|^2 = #anc(a) + #anc(b) - 2 M[a].M[b] = dist(a, b)
%
% with dist the count-to-dot distance of #4449 (different trees meet at
% NONE). For p over nodes, with mu = sum_v p_v M[v]:
%
%     E_p[dist(v, c)] = |M[c] - mu|^2 + sum_v p_v |M[v] - mu|^2
%
% The second term doesn't depend on the candidate c, so the
% least-expected-distance pick and the nearest-to-mu pick agree, over
% the same candidates and with the same tie rule. Everything here is
% exact: probabilities are rationals and distances are integers.

:- module(soft_ancestry, [
    sa_row/3,              % +Forest, +V, -Cols (sorted ancestor columns)
    sa_mu/3,               % +Forest, +P (V-Prob list), -Mu (list, cols 0..N)
    sa_mu_sqdist/4,        % +Forest, +Mu, +C, -D   |M[C] - Mu|^2
    sa_expected_dist/4,    % +Forest, +P, +C, -E    E_p[dist(v, C)]
    sa_spread/3,           % +Forest, +P, -S        sum_v p_v |M[v] - Mu|^2
    sa_pick/2,             % +C-Score pairs, -C     least score, lowest ID
    sa_check_distribution/1 % +P
]).

:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(error)).
:- use_module(library(yall)).

% Lambdas that use an outer variable declare it with {Free}/[...]>>Body.
% Without that, a lambda expanded at compile time (library(yall) loaded
% before this file) gets a fresh copy of the outer variable.
:- use_module(wam_circuit_ancestry,
              [anc_forest_info/4, anc_parent/3, anc_spec_dist/4]).

%% sa_row(+F, +V, -Cols) is det.
%  The ancestor columns of node V (1..N): V, its ancestors and NONE (0),
%  in ascending order.
sa_row(F, V, Cols) :-
    anc_forest_info(F, N, _, _),
    (   integer(V), V >= 1, V =< N -> true
    ;   domain_error(node_1_to_n, V)
    ),
    chain(F, V, Chain),
    sort([0 | Chain], Cols).

chain(_, 0, []) :- !.
chain(F, V, [V | Rest]) :-
    anc_parent(F, V, P),
    chain(F, P, Rest).

%% sa_check_distribution(+P) is det.
%  P is a nonempty list of V-Prob with unique nodes, nonnegative rational
%  (or integer) probabilities summing to exactly 1.
sa_check_distribution(P) :-
    (   P = [_ | _] -> true ; domain_error(nonempty_distribution, P) ),
    pairs_keys_values(P, Vs, Ps),
    (   sort(Vs, S), length(S, L), length(Vs, L) -> true
    ;   domain_error(unique_nodes, Vs)
    ),
    forall(member(X, Ps),
           (   rational(X), X >= 0 -> true
           ;   domain_error(nonnegative_rational, X)
           )),
    sum_list(Ps, Sum),
    (   Sum =:= 1 -> true ; domain_error(probabilities_sum_to_1, Sum) ).

%% sa_mu(+F, +P, -Mu) is det.
%  Mu = sum_v p_v M[v], as a list over columns 0..N.
sa_mu(F, P, Mu) :-
    sa_check_distribution(P),
    anc_forest_info(F, N, _, _),
    N1 is N + 1,
    length(Zero, N1),
    maplist(=(0), Zero),
    foldl(add_row(F), P, Zero, Mu).

add_row(F, V-Pv, Mu0, Mu) :-
    sa_row(F, V, Cols),
    add_at(Mu0, 0, Cols, Pv, Mu).

add_at([], _, _, _, []).
add_at([X | Xs], I, Cols, Pv, [Y | Ys]) :-
    (   Cols = [I | Cols1] -> Y is X + Pv ; Cols1 = Cols, Y = X ),
    I1 is I + 1,
    add_at(Xs, I1, Cols1, Pv, Ys).

%% sa_mu_sqdist(+F, +Mu, +C, -D) is det.
sa_mu_sqdist(F, Mu, C, D) :-
    sa_row(F, C, Cols),
    sqdist(Mu, 0, Cols, 0, D).

sqdist([], _, _, D, D).
sqdist([X | Xs], I, Cols, D0, D) :-
    (   Cols = [I | Cols1] -> R = 1 ; Cols1 = Cols, R = 0 ),
    D1 is D0 + (R - X) * (R - X),
    I1 is I + 1,
    sqdist(Xs, I1, Cols1, D1, D).

%% sa_expected_dist(+F, +P, +C, -E) is det.
%  E_p[dist(v, C)] with dist from #4449's counting spec.
sa_expected_dist(F, P, C, E) :-
    foldl({F, C}/[V-Pv, E0, E1]>>( anc_spec_dist(F, V, C, D), E1 is E0 + Pv * D ),
          P, 0, E).

%% sa_spread(+F, +P, -S) is det.
%  sum_v p_v |M[v] - mu|^2: the candidate-independent constant.
sa_spread(F, P, S) :-
    sa_mu(F, P, Mu),
    foldl({F, Mu}/[V-Pv, S0, S1]>>( sa_mu_sqdist(F, Mu, V, D), S1 is S0 + Pv * D ),
          P, 0, S).

%% sa_pick(+Scored, -C) is det.
%  The candidate with the least score; ties go to the lowest ID.
sa_pick(Scored, C) :-
    (   Scored = [_ | _] -> true ; domain_error(nonempty_candidates, Scored) ),
    foldl([C1-S1, B0-T0, B-T]>>(
              (   S1 < T0 ; S1 =:= T0, C1 < B0 )
          ->  B = C1, T = S1
          ;   B = B0, T = T0 ),
          Scored, inf-inf, C-_).
