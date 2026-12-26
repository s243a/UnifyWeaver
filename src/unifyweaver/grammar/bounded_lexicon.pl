:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The word table of the bounded grammar (step G1 of
% docs/proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md).
%
% One lex(Surface, Class) row per way a word can be used. A word with
% several rows ("cut", "saw", "light") is ambiguous, and the parser tries
% every row. The table says what a word can be in a sentence. It never says
% which meaning it has: "cool" is an adjective here, not "cold" or "good".

:- module(bounded_lexicon, [
    lex/2,              % lex(?Surface, ?Class)
    class_shape/2,      % class_shape(-Class, -Lemmas)
    valid_class/1       % valid_class(+Class)
]).

:- use_module(library(lists)).
:- use_module(library(apply)).

:- discontiguous lex/2.

%% class_shape(-Class, -Lemmas)
%  The shapes a class may have, one per solution. Lemmas lists the variables
%  that hold a dictionary form; everything else is spelled out. Step G3
%  compiles the rules over these shapes, so its kernel holds for any words.
class_shape(determiner(Tag), []) :-
    member(Tag, [definite, indefinite_singular, indefinite_quantity]).
class_shape(adjective(Lemma), [Lemma]).
class_shape(noun(Lemma, Number, Countness), [Lemma]) :-
    member(Number-Countness, [singular-count, plural-count, singular-mass]).
class_shape(verb(Lemma, Form, Frame), [Lemma]) :-
    member(Form, [past, participle, base]),
    member(Frame, [transitive, motion]).
class_shape(function(Role), []) :-
    member(Role, [to_place, to_infinitive, be_past(singular), be_past(plural),
                  by, with, and, that, did, not, stop]).

%% valid_class(+Class)
%  A class has one of those shapes, with atoms as dictionary forms.
valid_class(Class) :-
    ground(Class),
    class_shape(Class, Lemmas),
    !,
    maplist(atom, Lemmas).

% Function words. "to" has two uses, and the grammar keeps them apart.
lex(the,  determiner(definite)).
lex(a,    determiner(indefinite_singular)).
lex(some, determiner(indefinite_quantity)).
lex(to,   function(to_place)).
lex(to,   function(to_infinitive)).
lex(was,  function(be_past(singular))).
lex(were, function(be_past(plural))).
lex(by,   function(by)).

% These appear only in the rules that recognise unsupported sentences.
lex(with, function(with)).
lex(and,  function(and)).
lex(that, function(that)).
lex(did,  function(did)).
lex(not,  function(not)).
lex('.',  function(stop)).

% Adjectives.
lex(cool,  adjective(cool)).
lex(old,   adjective(old)).
lex(big,   adjective(big)).
lex(light, adjective(light)).
lex(giant, adjective(giant)).
lex(cut,   adjective(cut)).
lex(gray,  adjective(gray)).
lex(grey,  adjective(gray)).

% Nouns.
lex(cat,    noun(cat, singular, count)).
lex(cats,   noun(cat, plural, count)).
lex(dog,    noun(dog, singular, count)).
lex(dogs,   noun(dog, plural, count)).
lex(sheep,  noun(sheep, singular, count)).
lex(sheep,  noun(sheep, plural, count)).
lex(giant,  noun(giant, singular, count)).
lex(giants, noun(giant, plural, count)).
lex(store,  noun(store, singular, count)).
lex(stores, noun(store, plural, count)).
lex(smoke,  noun(smoke, singular, count)).
lex(smokes, noun(smoke, plural, count)).
lex(light,  noun(light, singular, count)).
lex(lights, noun(light, plural, count)).
lex(saw,    noun(saw, singular, count)).
lex(saws,   noun(saw, plural, count)).
lex(axe,    noun(axe, singular, count)).
lex(axes,   noun(axe, plural, count)).
lex(axis,   noun(axis, singular, count)).
lex(axes,   noun(axis, plural, count)).
lex(wood,   noun(wood, singular, mass)).
lex(milk,   noun(milk, singular, mass)).

% Verbs with an object. "saw" is the past of "see" and the base form of
% "saw" (to saw wood).
lex(chased,   verb(chase, past, transitive)).
lex(chased,   verb(chase, participle, transitive)).
lex(chase,    verb(chase, base, transitive)).
lex(followed, verb(follow, past, transitive)).
lex(followed, verb(follow, participle, transitive)).
lex(follow,   verb(follow, base, transitive)).
lex(saw,      verb(see, past, transitive)).
lex(seen,     verb(see, participle, transitive)).
lex(see,      verb(see, base, transitive)).
lex(saw,      verb(saw, base, transitive)).
lex(bought,   verb(buy, past, transitive)).
lex(bought,   verb(buy, participle, transitive)).
lex(buy,      verb(buy, base, transitive)).
lex(cut,      verb(cut, past, transitive)).
lex(cut,      verb(cut, participle, transitive)).
lex(cut,      verb(cut, base, transitive)).
lex(light,    verb(light, base, transitive)).
lex(walked,   verb(walk, past, transitive)).
lex(walked,   verb(walk, participle, transitive)).
lex(walk,     verb(walk, base, transitive)).

% Verbs of motion, which take a destination.
lex(went,     verb(go, past, motion)).
lex(ran,      verb(run, past, motion)).
lex(walked,   verb(walk, past, motion)).
