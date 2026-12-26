:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The sentences of tests/test_bounded_grammar.pl as JSON, for
% tests/test_grammar_chart.py and examples/ptx_rows/gpu_check_grammar.py:
%
%   swipl tests/grammar_chart_cases.pl > cases.json
%
%   {"fixtures": [{"id": .., "input": .., "options": ..}, ...],
%    "sentences": [..], "shapes": [..], "with_new_words": [..], "new_words": "..",
%    "classes": [..], "word_classes": [[word, class], ..]}
%
% Inputs and options are Prolog terms, as text. `sentences` are the ones the
% brute-force parser settles: every one of up to 5 words over two small
% vocabularies, and 3,000 random ones. `shapes` has every pattern and refused
% construction with every choice of determiner or none and number of adjectives
% (300 choices where there are more), so that long phrases late in a sentence
% occur too. `with_new_words` are random sentences whose words are partly
% replaced by a word that is broken, unknown or over the class limit, some of
% them too long; `new_words` is the options text that defines those words.
% `classes` are the shapes a word class may have, with LEMMA for the dictionary
% form, and `word_classes` says which of them each word of the table has.

:- use_module(library(http/json)).
:- consult(test_bounded_grammar).

:- initialization(write_cases, main).

write_cases :-
    findall(_{id:Id, input:Input, options:Options},
            ( fixture(Id, _, Input0, Options0, _),
              fixture_options(Options0, Options1),
              text(Input0, Input), text(Options1, Options) ),
            Fixtures),
    short_sentences(ambiguous, S1),
    short_sentences(refused, S2),
    random_sentences(accepted, 1500, S3),
    random_sentences(refused, 1500, S4),
    append([S1, S2, S3, S4], All),
    maplist(sentence_text, All, Sentences),
    findall(S, shaped_sentence(S), Shaped),
    maplist(sentence_text, Shaped, Shapes),
    spoilt_words(Options),
    text(Options, NewWords),
    append(S3, S4, Random),
    set_random(seed(5)),
    maplist(spoil, Random, Spoilt0),
    maplist(sentence_text, Spoilt0, Spoilt),
    findall(T, class_text(T, _), Classes),
    findall([Word, T], ( lex(Word, Class), class_text(T, Shape), \+ Shape \= Class ), WordClasses),
    json_write_dict(user_output, _{classes:Classes, word_classes:WordClasses,
                                   fixtures:Fixtures, sentences:Sentences, shapes:Shapes,
                                   with_new_words:Spoilt, new_words:NewWords}, [width(0)]),
    nl.

class_text(Text, Shape) :-
    bounded_lexicon:class_shape(Shape, Lemmas),
    \+ \+ ( maplist(=('LEMMA'), Lemmas), format(string(T), "~w", [Shape]), nb_setval(class_text, T) ),
    nb_getval(class_text, Text).

text(Term, Text) :- format(string(Text), "~q", [Term]).

sentence_text(Words, Text) :-
    atomic_list_concat(Words, ' ', Atom),
    atom_string(Atom, String),
    text(String, Text).

shaped_sentence(Words) :-
    set_random(seed(23)),
    ( pattern(_, Slots) ; refused(_, Slots) ),
    findall(Shape, shape(Slots, 16, Shape), All),
    length(All, Count),
    (   Count =< 300 -> Some = All
    ;   random_permutation(All, Mixed), length(Some, 300), append(Some, _, Mixed)
    ),
    member(Shape, Some),
    maplist(shape_words, Shape, Parts),
    append(Parts, Words).

% shape(+Slots, +Room, -Shape): each noun phrase with a number of adjectives
% and with or without a determiner, 16 words at most.
shape([], _, []).
shape([Slot | Slots], Room, [Shape | Shapes]) :-
    (   Slot = np(R) -> between(0, 2, Adjectives), Shape = noun_phrase(R, Adjectives, Det)
    ;   Slot = long_np(R) -> between(3, 13, Adjectives), Shape = noun_phrase(R, Adjectives, Det)
    ;   Adjectives = 0, Det = no, Shape = Slot
    ),
    member(Det, [no, yes]),
    ( Det == yes -> Length is Adjectives + 2 ; Length is Adjectives + 1 ),
    length(Slots, Least),
    Left is Room - Length,
    Left >= Least,
    shape(Slots, Left, Shapes).

shape_words(noun_phrase(R, Count, Det), Words) :- !,
    findall(NP, np_slots(R, Count, NP), [Bare, WithDet]),
    ( Det == yes -> NP = WithDet ; NP = Bare ),
    repeat,
    maplist(random_word, NP, Words),
    lay(NP, Words, 0, Items),
    agreeing(Items),
    !.
shape_words(Slot, Words) :- random_words(Slot, Words).

% One word of each kind that stops a sentence, and two that don't.
spoilt_words([extra_words([
    lex(blorb, noun(blorb, dual, count)),
    lex(snib, adjective(snib)), lex(snib, adjective(snib)),
    lex(quint, adjective(quint)), lex(quint, noun(quint, singular, count)),
    lex(quint, verb(quint, past, transitive)), lex(quint, verb(quint, base, transitive)),
    lex(quint, verb(quint, participle, transitive)),
    lex(bat, noun(bat, singular, count)),
    lex(duck, noun(duck, singular, count)), lex(duck, verb(duck, base, transitive))])]).

spoil(Words0, Words) :-
    random_between(0, 3, Times),
    spoil(Times, Words0, Words1),
    ( maybe(0.1) -> append(Words1, Words1, Words) ; Words = Words1 ).

spoil(0, Words, Words) :- !.
spoil(N, Words0, Words) :-
    length(Words0, Length),
    random_between(1, Length, At),
    nth1(At, Words0, _, Rest),
    random_member(New, [blorb, snib, quint, zebra, bat, duck]),
    nth1(At, Words1, New, Rest),
    N1 is N - 1,
    spoil(N1, Words1, Words).
