% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
% marks.pl: the mark that ../../sentence_claims/claims.pl gives to one word of a sentence. claims.pl is loaded and not changed.
%
%   own    the word is an event itself        above   it isn't, and the mark is that of the nearest event it hangs on
%   pos    claimed      neg   denied      none   only mentioned, supposed or planned      depends   the readings of the sentence differ
%
% and why it isn't claimed, which the marks alone don't say:
%   denied     a "not", "refused to", "without"
%   supposed   "may", "would", "if", "reportedly"
%   aimed      "wanted to", "voted to"
%   reported   "said that", "claimed that"
%   unclear    a link or a word that claims.pl has no rule for, or readings that differ. A gap in the rules says nothing on the sentence
:- consult('../../sentence_claims/claims.pl').

marked(T, I, Whose, Mark, Why) :-
    ( event(T, I) -> E = I, Whose = own ; tok(T, I, _, _, _, _, H), H >= 0, up(T, H, E, _) -> Whose = above ),
    readings(T, Rs), findall(M, ( member(R, Rs), once(inner(T, R, E, _, M)) ), L), sort(L, Ms), ( Ms = [Mark] -> true ; Mark = depends ), once(why(Mark, T, E, Why)), !.
marked(_, _, nothing, nothing, unclear).

why(pos, _, _, claimed).
why(neg, _, _, denied).
why(depends, _, _, unclear).
why(none, T, E, supposed) :- soft(T, E).
why(none, T, E, Why) :- link(T, E, P, K), ( outer_why(K, T, E, Why) ; why(none, T, P, Why) ).
why(none, _, _, unclear).
outer_why(mentioned, T, E, supposed) :- mark(T, E, M), only_if(M).
outer_why(mentioned, _, _, unclear).
outer_why(under(How), _, _, Why) :- \+ settles(How, _, _), How =.. [F, W], \+ takes_as_fact(W), ( F = that -> Why = reported ; F = to -> Why = aimed ; F = whether -> Why = supposed ; Why = unclear ).

marks :- load(Asked, _), forall(member(T-N, Asked), ( atom_number(N, I), marked(T, I, W, M, Why), format('~w\t~w\t~w~n', [W, M, Why]) )).
