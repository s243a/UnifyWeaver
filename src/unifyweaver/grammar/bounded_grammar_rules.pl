:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The bounded grammar itself (step G1 of
% docs/proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md). Every rule is
% written once, here, and used in two ways:
%
%   - SWI-Prolog compiles it as an ordinary DCG, which bounded_grammar.pl
%     runs with phrase/2 over a list of words;
%   - grammar_rule/1 keeps the rule as written, and indexed_grammar.pl
%     translates it into clauses over numbered word positions.
%
% The input is a list of token(Position, Surface, Classes), where Classes are
% the rows of the word table for that word. Only word//3 looks at a token.
% No rule mentions a content word such as "cat".

:- module(bounded_grammar_rules, [
    sentence//1,        % sentence(-Tree)
    unsupported//1,     % unsupported(-Name)
    grammar_rule/1,     % grammar_rule(?Rule)
    agrees/3            % agrees(+Determiner, ?Number, ?Countness)
]).

% Keep a copy of each rule next to its compiled form. The copies sit between
% the clauses of one predicate, so SWI's warning about that is switched off.
:- style_check(-discontiguous).
term_expansion((Head --> Body), [grammar_rule((Head --> Body)), Clause]) :-
    dcg_translate_rule((Head --> Body), Clause).

% ---------------------------------------------------------------------------
% The four sentence patterns
%
% V is the verb, A the agent, P the thing acted on, D the destination and
% G the goal of the trip.
% ---------------------------------------------------------------------------

% The cat chased the dog.
sentence(transitive(V, A, P)) -->
    np(A, _), verb(past, transitive, V), np(P, _).

% The dog was chased by the cat.
sentence(passive(V, A, P)) -->
    np(P, Number), function(be_past(Number)), verb(participle, transitive, V),
    function(by), np(A, _).

% The cat went to the store.
sentence(motion(V, A, D)) -->
    np(A, _), verb(past, motion, V), function(to_place), np(D, _).

% The cat went to the store to buy some smokes.
sentence(motion_purpose(V, A, D, G)) -->
    np(A, _), verb(past, motion, V), function(to_place), np(D, _), purpose(A, G).

% The one who intends to act is the one who travels, so A is passed in.
purpose(A, intended(V, A, P)) -->
    function(to_infinitive), verb(base, transitive, V), np(P, _).

% ---------------------------------------------------------------------------
% Noun phrases: an optional determiner, up to 2 adjectives, a noun
% ---------------------------------------------------------------------------

np(np(Det, Adjectives, Noun), Number) -->
    determiner(Det), adjectives(Adjectives), noun(Noun, Number, Countness),
    { agrees(Det, Number, Countness) }.

determiner(none) --> [].
determiner(det(I, W, Tag)) --> word(I, W, determiner(Tag)).

adjectives([]) --> [].
adjectives([A]) --> adjective(A).
adjectives([A, B]) --> adjective(A), adjective(B).

%% agrees(+Determiner, ?Number, ?Countness)
%  "a" needs one countable thing. "some", or no determiner at all, needs a
%  plural or a mass noun: "some cats", "milk", but not "some cat" or "cat".
agrees(det(_, _, definite), _, _).
agrees(det(_, _, indefinite_singular), singular, count).
agrees(det(_, _, indefinite_quantity), Number, Countness) :-
    plural_or_mass(Number, Countness).
agrees(none, Number, Countness) :-
    plural_or_mass(Number, Countness).

plural_or_mass(plural, count).
plural_or_mass(singular, mass).

% ---------------------------------------------------------------------------
% Single words
% ---------------------------------------------------------------------------

adjective(adj(I, W, Lemma)) --> word(I, W, adjective(Lemma)).
noun(noun(I, W, Lemma), Number, Countness) --> word(I, W, noun(Lemma, Number, Countness)).
verb(Form, Frame, verb(I, W, Lemma)) --> word(I, W, verb(Lemma, Form, Frame)).
function(Role) --> word(_, _, function(Role)).

word(I, W, Class) --> [token(I, W, Classes)], { member(Class, Classes) }.

% ---------------------------------------------------------------------------
% Constructions that are recognised and refused
%
% These build no tree. They exist so that the parser can say what is missing,
% and so that it doesn't call a parse list complete when the sentence also
% has a reading outside the grammar: "the cat went to cut wood" parses with
% "cut wood" as a place. If several rules fit, the first one is reported.
% ---------------------------------------------------------------------------

unsupported(second_sentence) -->
    sentence(_), function(stop), rest.

unsupported(negation) -->
    np(_, _), function(did), function(not), verb(base, transitive, _), np(_, _).

unsupported(coordination) -->
    sentence(_), function(and), sentence(_).
unsupported(coordination) -->
    sentence(_), function(and), np(_, _).
unsupported(coordination) -->
    np(_, _), function(and), np(_, _), predicate.

unsupported(relative_clause) -->
    np(_, _), function(that), predicate, predicate.
unsupported(relative_clause) -->
    sentence(_), function(that), predicate.

unsupported(with_phrase) -->
    sentence(_), function(with), np(_, _).
unsupported(with_phrase) -->
    np(_, _), function(with), np(_, _), predicate.

unsupported(agentless_passive) -->
    np(_, Number), function(be_past(Number)), verb(participle, transitive, _).

unsupported(second_destination) -->
    sentence(motion(_, _, _)), function(to_place), np(_, _).
unsupported(second_purpose) -->
    sentence(motion_purpose(_, _, _, _)), purpose(_, _).
unsupported(purpose_without_destination) -->
    np(_, _), verb(past, motion, _), purpose(_, _).
unsupported(purpose_without_motion) -->
    sentence(transitive(_, _, _)), purpose(_, _).
unsupported(purpose_without_motion) -->
    sentence(passive(_, _, _)), purpose(_, _).

unsupported(too_many_adjectives) -->
    any_sentence(Sizes), { memberchk(long, Sizes) }.

% What can follow the subject.
predicate --> verb(past, transitive, _), np(_, _).
predicate --> verb(past, motion, _), function(to_place), np(_, _).

% The four patterns again, with no limit on adjectives. Sizes says which noun
% phrases went over it.
any_sentence([A, P]) -->
    any_np(A, _), verb(past, transitive, _), any_np(P, _).
any_sentence([P, A]) -->
    any_np(P, Number), function(be_past(Number)), verb(participle, transitive, _),
    function(by), any_np(A, _).
any_sentence([A, D]) -->
    any_np(A, _), verb(past, motion, _), function(to_place), any_np(D, _).
any_sentence([A, D, P]) -->
    any_np(A, _), verb(past, motion, _), function(to_place), any_np(D, _),
    function(to_infinitive), verb(base, transitive, _), any_np(P, _).

any_np(short, Number) --> np(_, Number).
any_np(long, Number) -->
    determiner(Det), adjective(_), adjective(_), adjective(_), more_adjectives,
    noun(_, Number, Countness), { agrees(Det, Number, Countness) }.

more_adjectives --> [].
more_adjectives --> adjective(_), more_adjectives.

rest --> word(_, _, _).
rest --> word(_, _, _), rest.
