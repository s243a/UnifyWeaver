% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Who did what to whom in a long sentence, one action at a time. What no rule
% knows is skipped. These are the seven rules that ../missing_rules found, in
% a grammar of their own: src/unifyweaver/grammar is not touched.
%
%   swipl -q -g main -t halt clauses.pl < tokens.jsonl
%
% A word is tok(Place, Lowercase, Uses), Uses = [Class-Share, ...]. A reading is
%   act(Rule, Verb, Subject, Object, Strength)      places, or none
% and Strength is the share of its rarest word use: a chain is as strong as
% its weakest link.

:- module(clauses, [actions/2, readings/2, main/0]).
:- use_module(library(http/json)).
:- use_module(library(readutil)).
:- set_prolog_flag(double_quotes, codes).

% ---------------------------------------------------------------------------
% One action: a subject, what is skipped, a verb group, and what follows it
% ---------------------------------------------------------------------------

action(Rule, V, S, O) --> subject(S, Number), skipped, verb_group(Kind, V, Number), rest(Kind, Rule, O).

% Active, with or without an object.                 "won an award", "slept"
rest(active, with_object, O)  --> adverbs, object(O), { \+ time_word(O) }, doubt(0.9).
rest(active, no_object, none) --> no_object, doubt(0.5).
% "Is" and "was", and verbs like them.               "is a scheme", "was old"
rest(be, is_was, O)           --> adverbs, object(O).
rest(be, is_was, O)           --> adverbs, adjective(O), \+ peek(verb(part)).
rest(be, is_was, none)        --> adverbs, peek(prep).
% Passive, with "by" now or after a skip.            "was removed (in 2016) by the city"
rest(passive, passive_by, O)  --> adverbs, phrases, word(_, by, prep), object(O), { \+ time_word(O) }.
rest(passive, passive_as, O)   --> adverbs, object(O), { \+ time_word(O) }.             % was named the artist of the year
rest(passive, passive, none)  --> [].

% "A scheme based in Milan" looks the same as "a scheme failed in Milan", so
% a past form that could be a participle counts less.
doubt(D) --> { b_getval(used, L), ( member(I-verb(past)-_, L), nb_getval(both, B), memberchk(I, B) -> used(I, verb(past), D) ; true ) }.

% The next word can't begin an object.
no_object --> adverbs, ( at_end ; peek(prep) ; peek(comma) ; peek(stop) ; peek(conj) ; peek(to) ; peek(rel) ; peek(open) ; peek(dash) ), !.

% ---------------------------------------------------------------------------
% The verb group
% ---------------------------------------------------------------------------

verb_group(active, V, N)  --> adverbs, verb(past, V, N).                                    % ran
verb_group(active, V, N)  --> adverbs, verb(pres, V, N).                                    % runs
verb_group(active, V, _)  --> adverbs, word(_, _, modal), adverbs, word(V, _, verb(base)).  % will run
verb_group(active, V, _)  --> adverbs, word(_, _, do), adverbs, word(V, _, verb(base)).     % did not run
verb_group(active, V, _)  --> adverbs, have, adverbs, word(V, _, verb(part)).               % has run
verb_group(active, V, _)  --> adverbs, be(_), adverbs, word(V, _, verb(ing)).               % was running
verb_group(passive, V, _) --> adverbs, be(_), adverbs, word(V, _, verb(part)).              % was chased
verb_group(be, V, _)      --> adverbs, be(V).                                               % is
verb_group(be, V, _)      --> adverbs, word(V, W, verb(_)), { like_be(W) }.                 % became

verb(past, V, _)        --> word(V, _, verb(past)).
verb(pres, V, plural)   --> word(V, _, verb(base)).                                         % they run
verb(pres, V, singular) --> word(V, _, verb(pres)).

% "is", "will be", "has been", "is being"
be(V) --> word(V, _, be(pres)).
be(V) --> word(V, _, be(past)).
be(V) --> word(_, _, modal), adverbs, word(V, _, be(base)).
be(V) --> have, adverbs, word(V, _, be(part)).
be(V) --> word(_, _, modal), adverbs, word(_, _, have(base)), adverbs, word(V, _, be(part)).
be(V) --> ( word(_, _, be(pres)) ; word(_, _, be(past)) ), adverbs, word(V, _, be(ing)).

have --> word(_, _, have(pres)).
have --> word(_, _, have(past)).
have --> word(_, _, modal), adverbs, word(_, _, have(base)).

like_be(W) :- memberchk(W, [became, become, becomes, remained, remains, remain, seems, seemed]).

adverbs --> [].
adverbs --> ( word(_, _, adv) ; word(_, _, not) ), adverbs.

% ---------------------------------------------------------------------------
% Skipping between the subject and its verb. The fallback order: nothing,
% phrases like "of Peru", then anything between two commas or in brackets.
% ---------------------------------------------------------------------------

skipped --> phrases.
skipped --> phrases, word(_, _, comma), up_to_comma(30).
skipped --> phrases, brackets, skipped.

phrases --> [].
phrases --> word(_, _, prep), ( np(_, _) ; word(_, _, num) ), phrases.
phrases --> word(_, _, conj), np(_, _), phrases.

up_to_comma(_) --> word(_, _, comma).
up_to_comma(N) --> { N > 0, M is N - 1 }, [tok(_, _, U)], { \+ memberchk(comma-_, U), \+ memberchk(stop-_, U) }, up_to_comma(M).

brackets --> word(_, _, open), inside.
inside --> word(_, _, close), !.
inside --> [_], inside.

% ---------------------------------------------------------------------------
% Noun phrases: the head is the last noun or name
% ---------------------------------------------------------------------------

subject(S, N) --> np(S, N).
subject(S, N) --> word(S, W, pron), { nonvar(W), subject_pronoun(W, N) }.

% An object ends where its phrase ends: not "a bicycle" in "a bicycle hire scheme".
object(O) --> np(O, _), \+ next_is_noun, { \+ is_that(O) }.
object(O) --> word(_, _, money), word(O, _, num), \+ next_is_noun.                 % $600,000
is_that(O) :- nb_getval(words, Ws), arg(O, Ws, that).
next_is_noun, [A, T] --> [A, T], { A = tok(_, _, V), member(adj-P, V), P > 0.5, T = tok(_, _, U), member(C-S, U), memberchk(C, [noun, name]), S > 0.02 }.
next_is_noun, [T] --> [T], { T = tok(_, _, U), member(C-S, U), memberchk(C, [noun, name, hyphen, poss]), S > 0.02 }.

np(H, N) --> starts, before_head, head(H, N).
np(H, any) --> word(H, W, pron), { object_pronoun(W) }.

starts --> [].
starts --> word(_, _, det).

before_head --> [].
before_head --> modifier, before_head.
before_head --> head(_, _), word(_, _, poss), before_head.                 % Peru's

modifier --> word(_, _, adj).
modifier --> word(_, _, num).
modifier --> word(_, _, noun).
modifier --> word(_, _, name).
modifier --> word(_, _, verb(part)).                                        % the abandoned house
modifier --> word(_, _, verb(ing)).                                         % the invading army
modifier --> word(_, _, quote).
modifier --> word(_, '&', conj).
modifier --> word(_, _, hyphen).                                            % Pan-African

head(H, any) --> word(H, _, name).
head(H, N)   --> word(H, W, noun), { sub_atom(W, _, 1, 0, s) -> N = plural ; N = singular }.

adjective(A) --> word(_, _, adv), adjective(A).
adjective(A) --> word(_, as, prep), adjective(A).                          % as important as
adjective(A) --> [T], { T = tok(A, _, U), memberchk(adj-S, U), \+ ( memberchk(verb(part)-P, U), P >= S ), used(A, adj, S) }.

subject_pronoun(W, singular) :- memberchk(W, [he, she, it, this, that, one, everyone, someone]).
subject_pronoun(W, plural)   :- memberchk(W, ['I', i, they, we, you, these, those, many, some, others, most]).
object_pronoun(W) :- memberchk(W, [him, her, it, them, us, me, himself, herself, itself, themselves, one, this, that]).

time_word(H) :- nb_getval(words, Ws), arg(H, Ws, W),
    memberchk(W, [year, years, month, months, week, weeks, day, days, season, time, times, morning, night, today, monday, tuesday, wednesday, thursday,
                  friday, saturday, sunday, january, february, march, april, may, june, july, august, september, october, november, december]).

% ---------------------------------------------------------------------------
% Words. Each one read leaves its share behind.
% ---------------------------------------------------------------------------

word(I, W, Class) --> [tok(I, W, Uses)], { member(Class-Share, Uses), used(I, Class, Share) }.
peek(Class), [T] --> [T], { T = tok(_, _, U), memberchk(Class-_, U) }.
at_end([], []).

used(I, Class, Share) :- b_getval(used, L), b_setval(used, [I-Class-Share|L]).

% ---------------------------------------------------------------------------
% All readings, then the strongest ones that don't use a word in two ways
% ---------------------------------------------------------------------------

%% readings(+Tokens, -Readings)
readings(Ts, Rs) :-
    findall(W, member(tok(_, W, _), Ts), Ws), T =.. [w|Ws], nb_setval(words, T),
    findall(I, ( member(tok(I, _, U), Ts), memberchk(verb(past)-_, U), memberchk(verb(part)-_, U) ), Both), nb_setval(both, Both),
    findall(R, ( tails(Ts, before, Tail), one(Tail, R) ), Rs0),
    sort(Rs0, Rs).

% A subject doesn't follow a preposition, and starts where its phrase starts.
tails([T|Ts], B, Tail) :-
    ( may_start(B, T), Tail = [T|Ts] ; tails(Ts, T, Tail) ).
may_start(before, _) :- !.
may_start(tok(_, _, U), tok(_, _, T)) :-
    \+ ( member(C, [prep, det, poss, hyphen, money, count]), memberchk(C-_, U) ),
    (   ( memberchk(det-_, T) ; memberchk(pron-_, T) ) -> true
    ;   \+ ( member(C, [noun, name, adj, verb(part)]), memberchk(C-S, U), S > 0.5 )
    ).

one(Tail, r(Strength, Size, act(Rule, V, S, O), Used)) :-
    b_setval(used, []),
    call_with_inference_limit(findall(x(Rule0, V0, S0, O0, U0), ( phrase(action(Rule0, V0, S0, O0), Tail, _), b_getval(used, U0) ), Xs), 3000000, Limit),
    Limit \== inference_limit_exceeded,
    member(x(Rule, V, S, O, Used0), Xs),
    sort(Used0, Used), length(Used, Size),
    foldl([_-_-A, B, C]>>(C is min(A, B)), Used, 1.0, Strength).

%% actions(+Tokens, -Actions)
%  The sure readings first, then those in doubt ("a scheme based in Milan").
%  In each group the strongest first, and among equals the longest.
actions(Ts, As) :-
    readings(Ts, Rs), sort(2, @>=, Rs, R1), sort(1, @>=, R1, R2),
    partition([r(_, _, _, U)]>>( member(I-verb(past)-A, U), member(I-verb(past)-B, U), A \== B ), R2, Doubt, Sure),
    append(Sure, Doubt, R3), pick(R3, [], As).

pick([], _, []).
pick([r(S, _, act(R, V, A, O), U)|Rs], Seen, As) :-
    (   S >= 0.02, agrees(U, V, Seen), \+ memberchk(object(A), Seen), \+ ( O \== none, memberchk(subject(O), Seen) )
    ->  As = [act(R, V, A, O, S)|More], append([object(O), subject(A)|U], Seen, Seen1)
    ;   As = More, Seen1 = Seen ),
    pick(Rs, Seen1, More).

% The verb is new, and no word is used as something else.
agrees(U, V, Seen) :-
    \+ memberchk(V-_-_, Seen),
    \+ ( member(I-C-_, U), member(I-D-_, Seen), C \== D ).

main :- set_stream(user_input, encoding(utf8)), nb_setval(used, []),
    repeat, read_line_to_string(user_input, L),
    ( L == end_of_file -> ! ; answer(L), fail ).

answer(L) :-
    atom_json_dict(L, Ls, []),
    findall(tok(I, W, Us), ( nth1(I, Ls, [W0, Us0]), atom_string(W, W0),
                             findall(C-S, ( member([C0, S], Us0), term_to_atom(C, C0) ), Us) ), Ts),
    actions(Ts, As),
    findall([R, V, S, O, X], member(act(R, V, S, O, X), As), Out),
    json_write(current_output, Out, [width(0)]), nl.
