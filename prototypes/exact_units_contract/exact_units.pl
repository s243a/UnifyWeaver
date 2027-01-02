% SPDX-License-Identifier: MIT OR Apache-2.0
% Research-only hard-evidence classifier for already interpreted exact intervals.
:- module(exact_units, [exact_evidence/3]).
:- use_module(library(error), [must_be/2, domain_error/2]).
:- use_module(library(apply), [maplist/3, foldl/4]).
:- use_module(library(lists), [memberchk/2]).

% No offset, approximate, ambiguous, composite, or policy-dependent units.
% Scale as a pair of independently specified integers, never a decimal float.
unit_scale(m, length, 1, 1).
unit_scale(cm, length, 1, 100).
unit_scale(ft, length, 381, 1250).
unit_scale(km, length, 1000, 1).
unit_scale(m_s, speed, 1, 1).
unit_scale(km_h, speed, 5, 18).

require(Cond, Kind, Value) :-
    ( call(Cond) -> true ; domain_error(Kind, Value) ).

exact_number(Raw, Value) :-
    require((Raw = q(N,D), integer(N), integer(D), D > 0), exact_fraction, Raw),
    Value is N rdiv D.

canonical(Unit, Raw, Value, Dim) :-
    require(unit_scale(Unit,Dim,SN,SD), exact_unit, Unit),
    require((SN > 0, SD > 0), positive_scale, Unit),
    exact_number(Raw, X),
    Value is X * (SN rdiv SD).

endpoint(End) :- require(memberchk(End, [open,closed]), interval_endpoint, End).
valid_interval(L, LC, H, HC) :-
    ( L < H ; L =:= H, LC == closed, HC == closed ).

% All inputs must already belong to the same entity, occurrence, context,
% reading, dimension and hard-evidence stratum. This API checks dimension,
% number/interval validity and operator; it does not infer the other keys.
% A malformed row errors even if earlier rows already yield both signs.
exact_evidence(Observations, Query, Result) :-
    must_be(ground, Observations-Query),
    require(acyclic_term(Observations-Query), acyclic_term, Observations-Query),
    must_be(list, Observations),
    require(Query = query(Op,T,Unit), exact_query, Query),
    require(memberchk(Op,[lt,le,gt,ge]), comparison_operator, Op),
    canonical(Unit,T,Threshold,Dim),
    maplist(observation_bits(Op,Threshold,Dim), Observations, Bits),
    foldl(join_signs, Bits, signs(0,0), Computed),
    Result = Computed.

observation_bits(Op,T,Dim,Obs,Signs) :-
    require(Obs = interval(L,LC,H,HC,U), exact_interval, Obs),
    endpoint(LC), endpoint(HC),
    canonical(U,L,Lo,LD), canonical(U,H,Hi,HD),
    require((Dim == LD, Dim == HD), matching_dimension, Obs),
    require(valid_interval(Lo,LC,Hi,HC), nonempty_interval, Obs),
    supported(Op, Lo, LC, Hi, HC, T, P),
    complement(Op, Other),
    supported(Other, Lo, LC, Hi, HC, T, N),
    Signs = signs(P,N).

% Universal endpoint conditions over a declared NONEMPTY finite interval.
% The complement gives independent refutation, not negation as failure.
supports(lt, _, _, H, HC, T) :- ( H < T ; H =:= T, HC == open ).
supports(le, _, _, H, _, T) :- H =< T.
supports(gt, L, LC, _, _, T) :- ( L > T ; L =:= T, LC == open ).
supports(ge, L, _, _, _, T) :- L >= T.
supported(Op,L,LC,H,HC,T,Bit) :-
    ( supports(Op,L,LC,H,HC,T) -> Bit = 1 ; Bit = 0 ).

complement(lt,ge).
complement(le,gt).
complement(gt,le).
complement(ge,lt).

join_signs(signs(P,N), signs(P0,N0), signs(P1,N1)) :-
    P1 is max(P,P0), N1 is max(N,N0).
