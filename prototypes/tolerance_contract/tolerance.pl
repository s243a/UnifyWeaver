% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
% tolerance.pl: how much tolerance does an answer withstand, and which tolerance was chosen? Two questions, kept apart.
%
%   withstands(Shape, V, Way, N, Sign, Limit)   "about V" and the question "is it Way than N?". The answer Sign holds for every tolerance in Limit:
%                                               below(T), up to but not T; upto(T), T included; any. T is a share of V, an exact fraction.
%   answer(said(Word, V, Kind), Way, N, Context, answer(State, How, Withstands))
%                                               the same with the tolerance that is declared for Word and Kind, if there is one
%   settle(Hard, Silence, Assumed, Default, State, Tag)     hard evidence first, then what rests on an assumption, then a default
%
% Nothing else loads this file, and NO TOLERANCE IS DECLARED HERE. That is a choice still to be made, by whoever declares
%   default_tolerance(Word, Kind, Tolerance)            the rule
%   assume(Context, tolerance(Word, Kind, Tolerance))   another one for one question or context; it goes before the rule
% with a Tolerance of relative(T), absolute(A), min(X, Y) or max(X, Y).
:- use_module(library(lists)).
:- dynamic default_tolerance/3, assume/2.
:- multifile default_tolerance/3, assume/2.

% ---- 1. What an answer withstands ----------------------------------------------------------------------------------------------------
% R is how far the size may be from V. Two shapes:
%   both    "about V":  from V-R to V+R, both ends included, R >= 0
%   under   "nearly V": from V-R, included, to V, left out, R > 0
% holds_if(Shape, Way, Sign, V, N, R, Condition): every size in there gives this sign exactly if the condition is met. controls.pl checks the
% table for all fractions V, N and R at once.
holds_if(both, more, for,     V, N, R, R <  V-N).
holds_if(both, more, against, V, N, R, R =< N-V).
holds_if(both, less, for,     V, N, R, R <  N-V).
holds_if(both, less, against, V, N, R, R =< V-N).
holds_if(both, least, for,     V, N, R, R =< V-N).          % "at least N"
holds_if(both, least, against, V, N, R, R <  N-V).
holds_if(both, most, for,     V, N, R, R =< N-V).           % "at most N"
holds_if(both, most, against, V, N, R, R <  V-N).
holds_if(under, more, for,     V, N, R, R <  V-N).
holds_if(under, more, against, V, N, _, V =< N).
holds_if(under, less, for,     V, N, _, V =< N).
holds_if(under, less, against, V, N, R, R =< V-N).
holds_if(under, least, for,     V, N, R, R =< V-N).
holds_if(under, least, against, V, N, _, V =< N).
holds_if(under, most, for,     V, N, _, V =< N).
holds_if(under, most, against, V, N, R, R <  V-N).

% Sizes are above 0 and exact: whole numbers, or fractions such as 1609344 rdiv 1000. A float is an error and no silence, because its limit would be
% a little off.
withstands(Shape, V0, Way, N0, Sign, Limit) :- size(V0, V), size(N0, N), holds_if(Shape, Way, Sign, V, N, R, C), limit(C, R, V, Shape, Limit).
size(E, X) :- exact(E, X), ( X > 0 -> true ; throw(error(domain_error(size_above_0, E), _)) ).
exact(E, X) :- X is E, ( rational(X) -> true ; throw(error(type_error(exact_fraction, E), _)) ).
limit(C, R, V, Shape, Limit) :-
    (   C = (R0 < E), R0 == R -> T is E rdiv V, T > 0, Limit = below(T)
    ;   C = (R0 =< E), R0 == R -> T is E rdiv V, ( Shape == both -> T >= 0 ; T > 0 ), Limit = upto(T)
    ;   call(C), Limit = any ).
within(any, _).
within(below(T), X) :- X < T.
within(upto(T), X) :- X =< T.

% ---- 2. The tolerance that is declared ---------------------------------------------------------------------------------------------------
shape(nearly, under) :- !.
shape(almost, under) :- !.
shape(_, both).
share(relative(E), _, T) :- exact(E, T), ( T >= 0 -> true ; throw(error(domain_error(tolerance, E), _)) ).
share(absolute(E), V, T) :- exact(E, A), ( A >= 0 -> T is A rdiv V ; throw(error(domain_error(tolerance, E), _)) ).
share(min(X, Y), V, T) :- share(X, V, A), share(Y, V, B), T is min(A, B).
share(max(X, Y), V, T) :- share(X, V, A), share(Y, V, B), T is max(A, B).
% Two that differ at the same level: neither is taken. The order in the file must not decide.
chosen(Word, Kind, Context, C) :- findall(T, assume(Context, tolerance(Word, Kind, T)), As), sort(As, S), S \== [], !, one(S, assume(Context), C).
chosen(Word, Kind, _, C) :- findall(T, default_tolerance(Word, Kind, T), Ds), sort(Ds, S), S \== [], !, one(S, default_rule, C).
chosen(_, _, _, none).
one([T], From, tolerance(T, From)) :- !.
one(Ts, From, differ(Ts, From)).

% "exactly" has no tolerance, and its answer is hard. Any other word needs one. Whether a bare number does is open, so it is a word here: bare.
answer(said(Word, V0, Kind), Way, N, Context, answer(State, How, W)) :- shape(Word, Shape), size(V0, V),
    findall(G-L, withstands(Shape, V, Way, N, G, L), Ws), ( Ws = [Sign-Limit] -> W = Sign-Limit ; Ws = [], W = none ),
    (   Word == exactly -> How = hard, sign_at(W, 0, State)
    ;   W = Sign-any -> State = Sign, How = whatever_the_tolerance
    ;   chosen(Word, Kind, Context, C), (
            C = tolerance(T, From) -> share(T, V, X), ( Shape == under -> X > 0 ; true ), sign_at(W, X, State0),
                ( State0 == silent -> State = insufficient, How = straddles(T, From) ; State = State0, How = assumed(T, From) )
        ;   C = differ(_, _) -> State = insufficient, How = C
        ;   State = insufficient, How = no_tolerance_declared ) ).
sign_at(Sign-Limit, X, Sign) :- within(Limit, X), !.
sign_at(_, _, silent).

% ---- 3. What goes first -------------------------------------------------------------------------------------------------------------------
% Hard: for, against, contradiction or silent. Silence says why it is silent: nothing_said, or something was said and it doesn't settle the
% question (straddles, unclear, not_read). Assumed: the signs that rest on an added premise. Default: what a prior offers, or none.
settle(Hard, _, _, _, Hard, hard) :- Hard \== silent, !.
settle(_, _, [Sign], _, Sign, assumed) :- !.
settle(_, _, [_, _|_], _, insufficient, assumptions_differ) :- !.
settle(_, nothing_said, [], Sign, Sign, default) :- Sign \== none, !.
settle(_, Why, [], _, insufficient, Why).
