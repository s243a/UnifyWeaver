% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% neighbours.pl with another idea of the closest parent, to compare with it: the
% one with the fewest categories anywhere below it, not the fewest children.
% Opt-in: descendants.py adds this file and its facts after neighbours.pl.
%
%   spans(X, P, W, D)    broader/4's links again: P is a parent category of X
%                        with W children and D distinct descendants, counted
%                        beforehand (P's own cycle, if any, not included)
%
% Only the choice of the parent differs. A parent is eligible if it has 2 to CAP
% children, and the first link wins a tie. The children looked up, the scores
% (5040 // children) and the codes are those of near/4 and near3/8.

% The eligible parent with the fewest descendants; fails if there is none.
% closer/3 is the control's own step: it keeps the pair with the smaller second.
:- mode(closest_span(+, -, -)).
:- ptx_id_inputs(closest_span/3, [1]).
closest_span(X, P, W) :-
    findall(P1-D1, ( spans(X, P1, W1, D1), W1 >= 2, narrow(W1) ), L),
    nth0(0, L, P0-D0),
    foldl(closer, L, P0-D0, P-_),
    aggregate_all(count, narrower(P, _), W).

% near/4 under that parent. With no eligible parent, W is that of the smallest
% parent over CAP, as in near/4.
:- mode(near_span(+, -, -, -)).
:- ptx_id_inputs(near_span/4, [1]).
near_span(X, Code, Y, W) :-
    findall(P1-D1, ( spans(X, P1, W1, D1), W1 >= 2, narrow(W1) ), L),
    (   nth0(0, L, P0-D0)
    ->  foldl(closer, L, P0-D0, P-_),
        findall(Y1, narrower(P, Y1), Ys),
        length(Ys, W),
        once(( member(Y, Ys), Y =\= X )),
        Code = 1
    ;   aggregate_all(min(W2), ( spans(X, _, W2, _), W2 >= 2 ), W)
    ->  Code = 2, Y = 0
    ;   Code = 0, Y = 0, W = 0
    ).

% near3/8 under that parent.
:- mode(near3_span(+, -, -, -, -, -, -, -)).
:- ptx_id_inputs(near3_span/8, [1]).
near3_span(X, Code, A, SA, B, SB, C, SC) :-
    findall(P1-D1, ( spans(X, P1, W1, D1), W1 >= 2, narrow(W1) ), L),
    (   nth0(0, L, P0-D0)
    ->  foldl(closer, L, P0-D0, P-_),
        findall(P2-V2, broader(X, P2, _, V2), LX),
        findall(Y, ( narrower(P, Y), Y =\= X ), Ys),
        findall(Y1-S1,
                ( member(Y1, Ys),
                  aggregate_all(sum(V), ( broader(Y1, Q, _, _), member(Q-V, LX) ), S1) ),
                Scored),
        foldl(top3, Scored, t(0, 0, 0, 0, 0, 0), t(A, SA, B, SB, C, SC)),
        Code = 1
    ;   (   once(( spans(X, _, W2, _), W2 >= 2 )) -> Code = 2 ; Code = 0 ),
        A = 0, SA = 0, B = 0, SB = 0, C = 0, SC = 0
    ).
