% SPDX-License-Identifier: MIT OR Apache-2.0
% Writes the pairs, their answers, and two sets of roles as JSON: the written
% ones (means/2) and those the bounded grammar parser reads (null if refused).
%
%   swipl -q -g main -t halt prototypes/role_voice_scoring/export_pairs.pl

:- use_module(library(http/json)).
:- use_module('../../tests/fixtures/role_voice_pairs').
:- use_module('../../src/unifyweaver/grammar/bounded_grammar').

main :-
    findall(_{id: Id, group: G, given: T, a: A, b: B, forward: F, backward: K},
            ( pair(Id, G, Given, A, B, F, K),
              ( Given = given(T, _) -> true ; T = null ) ),
            Pairs),
    findall(_{text: S, written: W, parser: P},
            ( means(S, M), written(M, W), parser(S, P) ),
            Sentences),
    json_write_dict(current_output, _{pairs: Pairs, sentences: Sentences}, [width(0)]),
    nl.

% Every event in every reading, also inside another event's role.
written(M, Events) :-
    findall(E, ( inside(M, ev(V, _, Rs)), event(V, Rs, E) ), Events).

inside(T, T) :- compound(T), T = ev(_, _, _).
inside(T, E) :- compound(T), arg(_, T, A), inside(A, E).

parser(S, Events) :-
    parse_sentence(S, result(complete, _, _, Parses)), !,
    findall(E,
            ( member(parse(H, _, Fs), Parses),
              member(event(H, X, V, _), Fs),
              findall(R-N, ( member(role(H, X, R, Y), Fs), member(entity(H, Y, N), Fs) ), Rs),
              event(V, Rs, E) ),
            Events).
parser(_, null).

event(V, Rs, _{verb: V, doer: D, acted: T}) :-
    ( memberchk(agent-D0, Rs), atom(D0) -> D = D0 ; D = "" ),
    ( memberchk(theme-T0, Rs), atom(T0) -> T = T0 ; T = "" ).
