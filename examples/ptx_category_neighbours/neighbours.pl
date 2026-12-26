% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Nearest neighbours of a Wikipedia category, as GPU row kernels.
%
% The facts come from categories.py, in the link file's order:
%   broader(X, P, W, V)  P is a parent category of X, W is how many children
%                        P has, and V is 5040 // W: sharing a small parent
%                        says more than sharing a big one
%   ranked(X, P, W, K)   the same links, K = 32*W + the link's place in X's list
%   narrower(P, Y)       P's children, for parents with at most CAP of them
%   narrow(W)            W =< CAP (a clause, with the table directives)
%
% Codes of near/4, near_join/4 and near3/8:
%   1  found
%   0  none: X has no parent with another child
%   2  not searched: X's closest shared parent has more than CAP children

% ---- 1. The closest parent: the one with the fewest children --------------
% A list of pairs and a fold that keeps the pair. The first link wins a tie.
:- mode(closest(+, -, -)).
:- ptx_id_inputs(closest/3, [1]).
closest(X, P, W) :-
    findall(P1-W1, broader(X, P1, W1, _), L),
    nth0(0, L, P0-W0),
    foldl(closer, L, P0-W0, P-W).

closer(P-W, _-W0, P-W) :- W < W0.
closer(_-W, P0-W0, P0-W0) :- W >= W0.

% The same answer without a list: two aggregates over a key made for them.
:- mode(closest_agg(+, -, -)).
:- ptx_id_inputs(closest_agg/3, [1]).
closest_agg(X, P, W) :-
    aggregate_all(min(K1), ranked(X, _, _, K1), K),
    aggregate_all(max(P1), ( ranked(X, P1, _, K2), K2 =:= K ), P),
    aggregate_all(min(W1), ranked(X, _, W1, _), W).

% ---- 2. How related two categories are: V summed over shared parents ------
% Two lists, gone through together.
:- mode(related(+, +, -)).
:- ptx_id_inputs(related/3, [1, 2]).
related(X, Y, S) :-
    findall(P-V, broader(X, P, _, V), LX),
    findall(Q, broader(Y, Q, _, _), LY),
    aggregate_all(sum(V1), ( member(P1-V1, LX), member(P1, LY) ), S).

% The same answer straight from the facts.
:- mode(related_facts(+, +, -)).
:- ptx_id_inputs(related_facts/3, [1, 2]).
related_facts(X, Y, S) :-
    aggregate_all(sum(V), ( broader(X, P, _, V), broader(Y, Q, _, _), Q =:= P ), S).

% ---- 3. A nearest neighbour: another child of the closest shared parent ---
% In steps: pick the parent from a list, then use it as the next key.
:- mode(near(+, -, -, -)).
:- ptx_id_inputs(near/4, [1]).
near(X, Code, Y, W) :-
    findall(P1-W1, ( broader(X, P1, W1, _), W1 >= 2 ), L),
    (   nth0(0, L, P0-W0)
    ->  foldl(closer, L, P0-W0, P-W),
        (   narrow(W)
        ->  findall(Y1, narrower(P, Y1), Ys),
            once(( member(Y, Ys), Y =\= X )),
            Code = 1
        ;   Code = 2, Y = 0
        )
    ;   Code = 0, Y = 0, W = 0
    ).

% The same answer from one list over the join.
:- mode(near_join(+, -, -, -)).
:- ptx_id_inputs(near_join/4, [1]).
near_join(X, Code, Y, W) :-
    findall(Y1-W1, ( broader(X, P, W1, _), W1 >= 2, narrower(P, Y1), Y1 =\= X ), L),
    (   nth0(0, L, Y0-W0)
    ->  foldl(closer, L, Y0-W0, Y-W), Code = 1
    ;   aggregate_all(min(W2), ( broader(X, _, W2, _), W2 >= 2 ), W)
    ->  Code = 2, Y = 0
    ;   Code = 0, Y = 0, W = 0
    ).

% ---- 4. The three most related children of the closest shared parent ------
% Lists feed lists: pick the parent, look its children up, score each of them
% as a pair, and fold the pairs into a top three (0-0 where there are fewer).
:- mode(near3(+, -, -, -, -, -, -, -)).
:- ptx_id_inputs(near3/8, [1]).
near3(X, Code, A, SA, B, SB, C, SC) :-
    findall(P1-W1, ( broader(X, P1, W1, _), W1 >= 2 ), L),
    (   nth0(0, L, P0-W0)
    ->  foldl(closer, L, P0-W0, P-W),
        (   narrow(W)
        ->  findall(P2-V2, broader(X, P2, _, V2), LX),
            findall(Y, ( narrower(P, Y), Y =\= X ), Ys),
            findall(Y1-S1,
                    ( member(Y1, Ys),
                      aggregate_all(sum(V), ( broader(Y1, Q, _, _), member(Q-V, LX) ), S1) ),
                    Scored),
            foldl(top3, Scored, t(0, 0, 0, 0, 0, 0), t(A, SA, B, SB, C, SC)),
            Code = 1
        ;   Code = 2, A = 0, SA = 0, B = 0, SB = 0, C = 0, SC = 0
        )
    ;   Code = 0, A = 0, SA = 0, B = 0, SB = 0, C = 0, SC = 0
    ).

% One if-then-else, not four clauses: that at most one of `S > SA`,
% `S =< SA, S > SB`, .. holds needs SA >= SB >= SC, which the compiler
% can't know, and a fold's step must have one proof.
top3(Y-S, t(A, SA, B, SB, C, SC), t(A1, SA1, B1, SB1, C1, SC1)) :-
    (   S > SA -> A1 = Y, SA1 = S,  B1 = A, SB1 = SA, C1 = B, SC1 = SB
    ;   S > SB -> A1 = A, SA1 = SA, B1 = Y, SB1 = S,  C1 = B, SC1 = SB
    ;   S > SC -> A1 = A, SA1 = SA, B1 = B, SB1 = SB, C1 = Y, SC1 = S
    ;             A1 = A, SA1 = SA, B1 = B, SB1 = SB, C1 = C, SC1 = SC
    ).
