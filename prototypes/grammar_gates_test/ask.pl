:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% John's reasoning loop, the side that asks: from the readings of a sentence to
% small blanks that a model like BERT can fill. For practice only.
%
%   ?- questions("the cat went to the dog that ran to the store to buy some milk", Q).
%   Q = [ask([the,'___',wanted,to,buy,milk], [cat,dog]),
%        ask([cats,'___',milk], [like,hate]), ask([dogs,'___',milk], [like,hate])].
%
% Where the readings agree on who does what, there is nothing to ask.

:- module(grammar_gate_questions, [questions/2, contested/2]).
:- use_module(library(lists)).
:- use_module('../../src/unifyweaver/grammar/bounded_grammar').
:- use_module('../../src/unifyweaver/grammar/bounded_lexicon').

%% contested(+Parses, -Deed)
%  Deed is deed(Act, What, Whos): the same thing done, by someone else in
%  another reading.
contested(Parses, deed(Act, What, Whos)) :-
    setof(Who, P^told(Parses, P, Act, Who, What), Whos),
    Whos = [_, _ | _].

told(Parses, H, Act, Who, What) :-
    member(parse(H, _, Facts), Parses),
    member(event(H, E, Act, _), Facts),
    member(role(H, E, agent, A), Facts), member(entity(H, A, Who), Facts),
    member(role(H, E, theme, T), Facts), member(entity(H, T, What), Facts).

%% suggests(?Act, -Better, -Worse)
%  Hidden assumptions, set by hand: whoever does Act to something tends to
%  Better it. Each would get a gate of its own, so a wrong one can be unlearned.
suggests(buy,   like, hate).
suggests(chase, want, avoid).

%% blank(+Deed, -Words, -Choices)
%  A question in words. The first choice speaks for the one it names. No
%  template has a "not": such models are known to overlook it.
blank(deed(Act, What, Whos), [the, '___', wanted, to, Act, Things], Whos) :-
    several(What, Things).
blank(deed(Act, What, Whos), [Many, '___', Things], [Better, Worse]) :-
    suggests(Act, Better, Worse),
    member(Who, Whos),
    several(Who, Many), several(What, Things).

several(Noun, Word) :- ( lex(Word0, noun(Noun, plural, _)) -> Word = Word0 ; Word = Noun ).

questions(Sentence, Questions) :-
    parse_sentence(Sentence, [nested(true)], result(complete, _, _, Parses)),
    findall(ask(Words, Choices), ( contested(Parses, Deed), blank(Deed, Words, Choices) ), Questions).
