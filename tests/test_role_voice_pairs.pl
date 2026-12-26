:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Checks on the sentence pairs in fixtures/role_voice_pairs.pl.
%
% Each pair has its answers written twice over: directly (yes, no, open,
% depends), and through what each sentence says. The rules below work the
% answers out from the second and compare them with the first, so a slip in
% either one usually fails. A slip in what a sentence says can pass if every
% pair it is in stays open. The rules are only for checking this file. They
% know the roles already and read no text.
%
% Usage (from repo root):
%   swipl -q -g run_tests -t halt tests/test_role_voice_pairs.pl

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(readutil)).
:- use_module(fixtures/role_voice_pairs).
:- use_module('../src/unifyweaver/grammar/bounded_grammar').

% ---------------------------------------------------------------------------
% From two meanings to an answer
% ---------------------------------------------------------------------------

readings(Sentence, Rename, Readings) :-
    once(means(Sentence, M)),
    ( M = either(R1, R2) -> Raw = [R1, R2] ; Raw = [M] ),
    maplist(rename(Rename), Raw, Readings).

rename(Rename, T0, T) :-
    (   atom(T0), memberchk(T0-New, Rename) -> T = New
    ;   compound(T0)
    ->  T0 =.. [F | Args0], maplist(rename(Rename), Args0, Args), T =.. [F | Args]
    ;   T = T0
    ).

% If the readings disagree, the answer depends on which was meant.
answer(As, Bs, Answer) :-
    findall(X, ( member(A, As), member(B, Bs), once(settle(A, B, X)) ), Xs),
    sort(Xs, Set),
    ( Set = [One] -> Answer = One ; Answer = depends ).

settle(A, B, Answer) :-
    (   forall(member(E, B), ( member(C, A), follows(C, E) )) -> Answer = yes
    ;   ( conflict(A, B) ; conflict(B, A) ) -> Answer = no
    ;   Answer = open
    ).

conflict(A, B) :-
    member(C, A), member(E, B), rules_out(C, E).

% "The dog chased the cat" gives "the cat was chased", and "the cat was not
% chased" gives "the dog did not chase the cat". A chase on Monday is a chase,
% but no chase on one occasion says nothing about another.
follows(ev(V, positive, R1), ev(V, positive, R2)) :- swapped_or_not(V, R1, R), subset(R2, R), !.
follows(ev(V, negative, R1), ev(V, negative, R2)) :- swapped_or_not(V, R1, R), covers(R, R2), !.
follows(ev(V, positive, R1), ev(V, negative, R2)) :- swap_cannot_hold(V), swap(R1, R), covers(R, R2), !.

% Saying no to R rules out Event.
rules_out(ev(V, negative, R1), ev(V, positive, R2)) :- swapped_or_not(V, R1, R), covers(R, R2), !.
rules_out(ev(V, positive, R1), ev(V, positive, R2)) :- swap_cannot_hold(V), swap(R1, R), covers(R, R2), !.

% Everything in the first list is in the second, at the same time.
covers(R1, R2) :-
    when_and_rest(R1, T1, Rest1), when_and_rest(R2, T2, Rest2),
    ( T1 == T2 -> true ; T1 == ever ),
    subset(Rest1, Rest2).

when_and_rest(R, T, Rest) :-
    ( select(time-T0, R, Rest0) -> T = T0, Rest = Rest0 ; T = unnamed, Rest = R ).

swapped_or_not(_, R, R).
swapped_or_not(V, R0, R) :- swap_means_same(V), swap(R0, R).

swap(R0, [agent-Y, theme-X | Rest]) :-
    select(agent-X, R0, R1), select(theme-Y, R1, Rest).

% ---------------------------------------------------------------------------
% What the parser reads, in the same form
% ---------------------------------------------------------------------------

parsed_events(Facts, Events) :-
    findall(ev(Verb, positive, Roles),
            ( member(event(_, E, Verb, asserted), Facts),
              findall(Role-Noun, ( member(role(_, E, Role, X), Facts),
                                   member(entity(_, X, Noun), Facts) ), Roles) ),
            Events).

:- begin_tests(role_voice_pairs).

test(count) :-
    pair_count(N),
    findall(Id, pair(Id, _, _, _, _, _, _), Ids),
    assertion(length(Ids, N)),
    sort(Ids, Unique),
    assertion(length(Unique, N)).

% The same question is not asked twice, in either order.
test(no_repeats) :-
    findall(G-S, ( pair(_, _, G, A, B, _, _), msort([A, B], S) ), All),
    sort(All, Unique),
    length(All, N),
    assertion(length(Unique, N)).

test(every_sentence_has_one_meaning) :-
    findall(S, ( pair(_, _, _, A, B, _, _), member(S, [A, B]) ), Used0),
    sort(Used0, Used),
    findall(S, means(S, _), Given0),
    msort(Given0, Given),
    assertion(Given == Used).

test(answers_follow_from_the_meanings,
     [forall(pair(Id, _, Given, A, B, Forward, Backward)), true(Got == Id-Forward-Backward)]) :-
    ( Given = given(_, Rename) -> true ; Rename = [] ),
    readings(A, [], As),
    readings(B, Rename, Bs),
    answer(As, Bs, F),
    answer(Bs, As, K),
    Got = Id-F-K.

% A conflict has no direction.
test(conflicts_go_both_ways) :-
    findall(Id, ( pair(Id, _, _, _, _, F, K), F \== K, memberchk(no, [F, K]) ), OneWay),
    assertion(OneWay == []).

% Counting words must not be enough: pairs with exactly the same words have
% to come out as each of yes, no and open.
test(same_words_every_answer) :-
    findall(F, ( pair(_, _, none, A, B, F, _), A \== B, words(A, W), words(B, W) ), Fs0),
    sort(Fs0, Fs),
    assertion(Fs == [no, open, yes]).

words(S, Words) :-
    split_string(S, " ", ".,\"", Parts),
    maplist(string_lower, Parts, Lower),
    msort(Lower, Words).

% Every reading has events in it, with nothing left unbound.
test(readings_are_filled_in) :-
    forall(means(S, M),
           ( readings(S, [], Rs), assertion(ground(M)), assertion(\+ member([], Rs)),
             assertion(forall(( member(R, Rs), member(E, R) ), E = ev(_, _, [_ | _]))) )).

% The parser reads exactly these in full, so one that stops being read, or
% starts to have other parses, fails here.
test(parser_agrees) :-
    findall(S, ( means(S, _), parse_sentence(S, result(complete, _, _, _)) ), Read0),
    msort(Read0, Read),
    findall(S, parser_reads(S), Pinned0),
    msort(Pinned0, Pinned),
    assertion(Read == Pinned),
    forall(( member(S, Read), once(means(S, M)) ),
           ( parse_sentence(S, result(complete, none, counts(N, _), Parses)),
             assertion(N == 1),
             assertion(Parses \== []),
             forall(member(parse(_, _, Facts), Parses),
                    ( parsed_events(Facts, Got), assertion(same_events(Got, M)) )) )).

parser_reads("The dog chased the cat.").
parser_reads("The cat was chased by the dog.").
parser_reads("The cat chased the dog.").
parser_reads("The dog was chased by the cat.").
parser_reads("The giant followed the sheep.").
parser_reads("The sheep was followed by the giant.").
parser_reads("The sheep followed the giant.").
parser_reads("The giant was followed by the sheep.").
parser_reads("The cat saw the giant.").
parser_reads("The giant was seen by the cat.").
parser_reads("The giant saw the cat.").
parser_reads("The cat was seen by the giant.").
parser_reads("The giant went to the store to buy milk.").
parser_reads("The giant bought milk.").
parser_reads("The giant went to the store.").

% The purpose of a trip is a second event to the parser, so it is left out here.
same_events(Got, Want) :-
    maplist(plain_event, Got, Events),
    maplist(plain_event, Want, Events).

plain_event(ev(V, P, R0), ev(V, P, R)) :-
    exclude([purpose-_]>>true, R0, R1),
    msort(R1, R).

% Those the parser refuses, it refuses for the reason this file is about.
test(parser_refuses_negation) :-
    parse_sentence("The dog did not chase the cat.", result(Status, _, _, _)),
    assertion(Status == unsupported(negation)).

% One row of blind readings per pair, in the same order, with this file's
% answer and at least one Claude reader and Gemini. Every reader agrees, except
% where role_voice_pairs_disputes.md records it.
test(readings_match_the_pairs) :-
    source_file(role_voice_pairs:pair_count(_), File),
    file_directory_name(File, Dir),
    atom_concat(Dir, '/role_voice_pairs_readings.tsv', Path),
    read_file_to_string(Path, Text, []),
    split_string(Text, "\n", "\r", [_Header | Lines0]),
    exclude(==(""), Lines0, Lines),
    findall(Id-Answer, ( member(L, Lines), split_string(L, "\t", "", [Id, Answer | _]) ), Rows),
    findall(Id-Answer, ( pair(Id0, _, _, _, _, F, K), atom_string(Id0, Id),
                         format(string(Answer), "~w/~w", [F, K]) ), Pairs),
    assertion(Rows == Pairs),
    forall(member(L, Lines),
           ( split_string(L, "\t", "", [Id, Answer | Cells]),
             assertion(length(Cells, 6)),
             append(Claude0, [Gemini], Cells),
             exclude(==(""), Claude0, Claude),
             assertion(sort(Claude, [Answer])),
             ( disputed(Id, Other) -> true ; Other = Answer ),
             assertion(Gemini == Other) )).

disputed("unclear_it_dog", "yes/open").

:- end_tests(role_voice_pairs).
