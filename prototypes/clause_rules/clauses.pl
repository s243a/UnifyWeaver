% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Who did what to whom in a long sentence, one action at a time. What no rule
% knows is skipped. These are the seven rules that ../missing_rules found, in
% a grammar of their own: src/unifyweaver/grammar is not touched.
%
%   swipl -q -g main -t halt clauses.pl -- all < tokens.jsonl      (plain: the seven rules alone)
%
% A word is tok(Place, Lowercase, Uses), Uses = [Class-Share, ...]. A reading is
%   act(Rule, Verb, Subject, Object, Strength)      places, or none
% and Strength is the share of its rarest word use: a chain is as strong as
% its weakest link.

:- module(clauses, [actions/2, readings/2, main/0]).

% With `all`, the six rules that join clauses are used too.
all :- nb_getval(rules, all).
:- use_module(library(http/json)).
:- use_module(library(readutil)).
:- set_prolog_flag(double_quotes, codes).

% ---------------------------------------------------------------------------
% One action: a subject, what is skipped, a verb group, and what follows it
% ---------------------------------------------------------------------------

action(Rule, V, S, O) --> subject(S, Number), skipped, verb_group(Kind, V, Number), rest(Kind, Rule, O).

% Active, with or without an object.                 "won an award", "slept"
rest(active, with_object, O)  --> adverbs, object(O), { \+ time_word(O) }, doubt(0.9).
rest(active, no_object, none) --> ( { all } -> \+ particle_object ; [] ), no_object, doubt(0.5).
rest(active, particle, O)     --> { all }, particle_object(O), doubt(0.9).                    % "carry out the work", "opened up possibilities"
rest(active, says, none)      --> { all, verb_word(W), tells(W) }, adverbs, clause_next, doubt(0.5).                  % "scholars believe it was a city"
rest(active, time, O)         --> { all }, adverbs, np(T, _), { time_word(T), verb_word(W), ( takes_time(W) -> O = T ; O = none ) }, doubt(0.9).     % "spent ten years", "died last year"
rest(active, number, O)       --> { all }, adverbs, word(O, _, num), no_object, doubt(0.9).   % "saved 200 (after the storm)"
% "Is" and "was", and verbs like them.               "is a scheme", "was old"
rest(be, is_was, O)           --> adverbs, object(O).
rest(be, is_was, O)           --> adverbs, adjective(O), \+ peek(verb(part)).
rest(be, is_was, none)        --> adverbs, peek(prep).
rest(be, is_was, O)           --> { all }, adverbs, [tok(O, W, _)], { memberchk(W, [many, few, several, some, most]) }, peek(prep).
% Passive, with "by" now or after a skip.            "was removed (in 2016) by the city"
rest(passive, passive_by, O)  --> adverbs, ( [] ; { all }, particle ), phrases, word(_, by, prep), object(O), { \+ time_word(O) }.
rest(passive, passive_as, O)   --> adverbs, object(O), { \+ time_word(O) }.             % was named the artist of the year
rest(passive, passive, none)  --> ( { all } -> \+ passive_goes_on ; [] ).
passive_goes_on --> adverbs, ( [] ; particle ), phrases, word(_, by, prep), object(O), { \+ time_word(O) }, !.
passive_goes_on --> adverbs, object(O), { \+ time_word(O) }, !.

% "A scheme based in Milan" looks the same as "a scheme failed in Milan", so
% a past form that could be a participle counts less.
doubt(D) --> { b_getval(used, L), ( member(I-verb(past)-_, L), nb_getval(both, B), memberchk(I, B) -> used(I, verb(past), D) ; true ) }.

% The next word can't begin an object.
particle --> word(_, W, prep), { memberchk(W, [up, out, off, down]) }.
particle_object(O) --> adverbs, particle, object(O), { \+ time_word(O) }.
particle_object --> particle_object(_), !.

% A whole clause comes next, without "that": a subject and its verb. Nothing of it is used up.
clause_next(Ts, Ts) :- b_getval(used, L), \+ \+ phrase(( subject(_, N), phrases, verb_group(_, _, N) ), Ts, _), b_setval(used, L).

no_object --> adverbs, ( at_end ; peek(prep) ; peek(comma) ; peek(stop) ; peek(conj) ; peek(to) ; peek(rel) ; peek(open) ; peek(dash) ; starts_with_ing ), !.

% ---------------------------------------------------------------------------
% The verb group
% ---------------------------------------------------------------------------

verb_group(active, V, N)  --> adverbs, verb(past, V, N).                                    % ran
verb_group(active, V, N)  --> adverbs, verb(pres, V, N).                                    % runs
verb_group(active, V, _)  --> adverbs, word(_, _, modal), adverbs, word(V, _, verb(base)).  % will run
verb_group(active, V, _)  --> adverbs, word(_, _, do), adverbs, word(V, _, verb(base)).     % did not run
verb_group(active, V, _)  --> adverbs, have, adverbs, participle(V).                         % has run
verb_group(active, V, _)  --> adverbs, be(_), adverbs, word(V, _, verb(ing)).               % was running
verb_group(passive, V, _) --> adverbs, be(_), adverbs, participle(V).                        % was chased
verb_group(be, V, _)      --> adverbs, be(V).                                               % is
verb_group(be, V, _)      --> adverbs, word(V, W, verb(_)), { like_be(W) }.                 % became

% After a helper "hosted" can only be a participle, so the share that says past counts too.
participle(V) --> { \+ all }, word(V, _, verb(part)).
participle(V) --> { all }, [tok(V, _, U)], { memberchk(verb(part)-A, U), ( memberchk(verb(past)-B, U), A + B =< 1.001 -> S is A + B ; S = A ), used(V, verb(part), S) }.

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
adverbs --> { all }, [tok(_, W, _)], { memberchk(W, [all, both, each]) }, \+ starts_np, adverbs.          % "were all given", "have both won"
starts_np --> ( word(_, _, det) ; word(_, _, noun) ; word(_, _, name) ), !.

% ---------------------------------------------------------------------------
% Skipping between the subject and its verb. The fallback order: nothing,
% phrases like "of Peru", then anything between two commas or in brackets.
% ---------------------------------------------------------------------------

skipped --> phrases.
skipped --> phrases, word(_, _, comma), up_to_comma(30).
skipped --> phrases, brackets, skipped.
skipped --> { all }, phrases, { b_getval(used, L) }, clause_on_noun, { weakest(L) }, phrases, ( [] ; word(_, _, comma) ).           % the cat that chased the dog was old

% A helper may follow here: "the cat that chased the dog was old".
relative_rest(K, O) --> rest(K, _, O).
relative_rest(active, O) --> adverbs, any_object(O), { \+ time_word(O) }, doubt(0.9).
relative_rest(active, none) --> { all }, adverbs, peek_verb, doubt(0.5).                       % the trees that grow here are old
peek_verb, [T] --> [T], { T = tok(_, _, U), ( member(C, [modal, be(pres), be(past), have(pres), have(past), do]) ; C = verb(F), member(F, [past, pres, base]) ), memberchk(C-S, U), S > 0.3, ! }.

clause_on_noun --> ( [] ; word(_, _, comma) ), word(_, W, rel), { memberchk(W, [who, which, that]) }, verb_group(K, _, _), relative_rest(K, _).
clause_on_noun --> ( [] ; word(_, _, comma) ), word(_, _, verb(part)), rest(passive, _, _).
clause_on_noun --> ( [] ; word(_, _, comma) ), word(_, _, verb(ing)), relative_rest(active, _).

% The clause is read on its own too, so its words stay free. Only its weakest share is kept, at place 0.
weakest(Before) :- b_getval(used, L), append(New, Before, L), !, foldl([_-_-A, B, C]>>(C is min(A, B)), New, 1.0, S), b_setval(used, [0-skipped-S|Before]).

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
subject(S, N) --> { all }, quantity, word(_, of, prep), np(S, N).            % most of the coal, 80% of it
subject(S, any) --> { all }, word(S, there, adv).                            % there are two clocks
subject(S, N) --> word(S, W, pron), { nonvar(W), subject_pronoun(W, N) }.

% An object ends where its phrase ends: not "a bicycle" in "a bicycle hire scheme".
any_object(O) --> \+ starts_with_ing, np(O, _), \+ next_is_noun, { \+ is_that(O) }.
object(O) --> any_object(O), \+ next_is_helper.
object(O) --> { all }, word(_, W, prep), { memberchk(W, [over, about, around]) }, peek(count), np(O, _), \+ next_is_noun.    % over 70 firms
object(O) --> { all }, ( [] ; word(_, W, prep), { memberchk(W, [about, around, over]) } ), word(_, _, num), [tok(O, P, _)], { memberchk(P, ['%', percent]) }, \+ next_is_noun.   % about 18% of it
object(O) --> word(_, _, money), word(O, _, num), ( unit ; [] ), \+ next_is_noun.     % $600,000, $259M
unit --> { all }, [tok(_, W, _)], { memberchk(W, [m, bn, b, k, million, billion, trillion]) }.
% "Began employing tactics" and "he expects people would come": no object here.
starts_with_ing, [T] --> [T], { all, T = tok(_, _, U), memberchk(verb(ing)-S, U), S > 0.5 }.
next_is_helper, [T] --> [T], { all, T = tok(_, _, U), member(C, [modal, be(pres), be(past), have(pres)]), memberchk(C-_, U) }.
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

head(H, _)   --> word(H, _, name).                                          % Germany exports, the Alps rise
head(H, N)   --> word(H, W, noun), { sub_atom(W, _, 1, 0, s) -> N = plural ; N = singular }.

adjective(A) --> word(_, _, adv), adjective(A).
adjective(A) --> word(_, as, prep), adjective(A).                          % as important as
adjective(A) --> [T], { T = tok(A, _, U), memberchk(adj-S, U), \+ ( memberchk(verb(part)-P, U), P >= S ), used(A, adj, S) }.

quantity --> [tok(_, W, _)], { memberchk(W, [most, some, many, much, half, part, all, both, several, few]) }.
quantity --> word(_, _, num), [tok(_, W, _)], { memberchk(W, ['%', percent]) }.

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
    % Where nothing tells the past from the participle. BERT often does.
    findall(I, ( member(tok(I, _, U), Ts), memberchk(verb(past)-A, U), memberchk(verb(part)-B, U), ( all -> A =:= B ; true ) ), Both), nb_setval(both, Both),
    findall(I, ( member(tok(I, _, U), Ts), memberchk(verb(base)-_, U) ), Base), nb_setval(base, Base),
    findall(R, ( tails(Ts, before, Tail), one(Tail, R) ), Rs0),
    sort(Rs0, Rs).

% A subject doesn't follow a preposition, and starts where its phrase starts.
tails([T|Ts], B, Tail) :-
    ( may_start(B, T), Tail = [T|Ts] ; tails(Ts, T, Tail) ).
may_start(before, _) :- !.
may_start(tok(I, W, U), _) :- all, member(verb(F)-S, U), memberchk(F, [past, pres, base]), S > 0.5, J is I-1, after_relative(J), \+ tells(W), !, fail.
may_start(tok(_, _, U), tok(_, that, _)) :- all, member(C-S, U), memberchk(C, [noun, name, comma]), S > 0.5, !, fail.
may_start(tok(_, _, U), tok(_, _, T)) :-
    \+ ( member(C, [prep, det, poss, hyphen, money, count]), memberchk(C-_, U), \+ ( all, memberchk(C, [prep, det]), memberchk(rel-_, U) ) ),
    (   ( memberchk(det-_, T) ; memberchk(pron-_, T) ; all, memberchk(adv-_, T) ) -> true
    ;   \+ ( member(C, [noun, name, adj, verb(part)]), memberchk(C-S, U), S > 0.5 )
    ).

% The word of the verb that was read last.
verb_word(W) :- b_getval(used, L), member(I-verb(_)-_, L), !, nb_getval(words, Ws), arg(I, Ws, W).
takes_time(W) :- memberchk(W, [spend, spends, spent, spending, take, takes, took, taken, taking, last, lasts, lasted, lasting]).
after_relative(J) :- J > 0, nb_getval(words, Ws), arg(J, Ws, W), memberchk(W, [who, which, that]).
tells(W) :- member(B, [say, said, think, thought, believ, know, knew, claim, suggest, hope, feel, felt, show, mean, find, found, ensur, indicat, argu, mention, wish, admit, agree,
                     announc, assum, understand, understood, realiz, realis, insist, note, guess, suppos, imagin, reveal, confirm, decid, warn, learn, state, declar, report, fear, prove, explain]),
    sub_atom(W, 0, _, _, B), !.

one(Tail, r(Strength, Size, act(Rule, V, S, O), Used)) :-
    b_setval(used, []),
    call_with_inference_limit(findall(x(Rule0, V0, S0, O0, U0), ( phrase(action(Rule0, V0, S0, O0), Tail, _), b_getval(used, U0) ), Xs), 3000000, Limit),
    Limit \== inference_limit_exceeded,
    member(x(Rule, V, S, O, Used0), Xs),
    sort(Used0, Used), length(Used, Size),
    foldl([_-_-A, B, C]>>(C is min(A, B)), Used, 1.0, Strength).

%% actions(+Tokens, -Actions)
%  The strongest first, and among equals the longest. Alone, the seven rules
%  put those in doubt last ("a scheme based in Milan").
actions(Ts, As) :-
    readings(Ts, Rs0), ( all -> join_readings(Ts, Rs0, Js), append(Rs0, Js, Rs) ; Rs = Rs0 ),
    sort(2, @>=, Rs, R1), sort(1, @>=, R1, R2),
    (   all -> R3 = R2
    ;   partition([r(_, _, _, U)]>>( member(I-verb(past)-A, U), member(I-verb(past)-B, U), A \== B ), R2, Doubt, Sure),
        append(Sure, Doubt, R3) ),
    pick(R3, [], As0), ( all -> borrow(As0, Ts, As) ; As = As0 ).

pick([], _, []).
pick([r(S, _, Act, U)|Rs], Seen, As) :-
    Act = act(_, V, A, O),
    (   S >= 0.02, agrees(U, V, Seen), fits(Act, Seen)
    ->  act_strength(Act, S, New), As = [New|More],
        ( joins(Act) -> append([object(O)|U], Seen, Seen1) ; append([object(O), subject(A)|U], Seen, Seen1) )
    ;   As = More, Seen1 = Seen ),
    pick(Rs, Seen1, More).

act_strength(act(R, V, A, O), S, act(R, V, A, O, S)).

% In one plain clause the object of an action isn't the subject of another.
fits(Act, _) :- joins(Act), !.
fits(act(_, _, A, O), Seen) :- \+ memberchk(object(A), Seen), \+ ( O \== none, memberchk(subject(O), Seen) ).

joins(act(R, _, _, _)) :- memberchk(R, [short_passive, short_ing, relative, relative_object, and_verb, and_passive, and_active, and_base, to_verb, to_passive, ing, opening]).

% ---------------------------------------------------------------------------
% The six rules that join clauses. A clause with no subject of its own says
% `borrowed`, and gets one once the other actions are known.
% ---------------------------------------------------------------------------

join_readings(Ts, Plain, Rs) :-
    findall(R, ( append(Before, Tail, Ts), Tail = [_|_], ( last(Before, B) -> true ; B = before ), one_join(B, Tail, Plain, R) ), Rs0),
    sort(Rs0, Rs).

one_join(B, Tail, Plain, r(Strength, Size, act(Rule, V, S, O), Used)) :-
    b_setval(used, []),
    findall(x(R0, V0, S0, O0, U0), ( phrase(join(B, R0, V0, S0, O0), Tail, _), b_getval(used, U0) ), Xs),
    member(x(Rule, V, S, O, Used0), Xs),
    sort(Used0, Used), length(Used, Size),
    foldl([_-_-A, X, C]>>(C is min(A, X)), Used, 1.0, Strength0),
    allowed(Rule, V, Plain, Tail),
    (   nb_getval(both, Both), memberchk(V, Both) -> tie(Rule, V, Plain, Cap), Strength is min(Strength0, Cap) ; Strength = Strength0 ).

% Where past and participle look alike. "The man worked in Milan" is a whole
% clause before it is a short one, and "was built and opened" stays passive.
tie(short_passive, V, Plain, 0.45) :- member(r(_, _, act(_, V, _, _), _), Plain), !.
tie(and_passive, _, _, 0.6) :- !.
tie(and_active, _, _, 0.6) :- !.
tie(_, _, _, 1.0).

% "And opened" goes on from a verb of the same form.
allowed(and_passive, V, Plain, _) :- !, once(( member(r(_, _, act(R, V1, _, _), _), Plain), V1 < V, memberchk(R, [passive, passive_by, passive_as]) )).
allowed(and_active, V, Plain, _) :- !, once(( member(r(_, _, act(R, V1, _, _), U), Plain), V1 < V, memberchk(R, [with_object, no_object, particle, says, time, number]), memberchk(V1-verb(part)-_, U) )).
allowed(and_base, V, _, _) :- !, nb_getval(base, Bs), once(( member(V1, Bs), V1 < V )).
% "Galois, a cousin of Lee, mentioned": a comma alone joins nothing where no verb came before.
allowed(and_verb, V, Plain, Tail) :- comma_alone(Tail), !, once(( member(r(_, _, act(_, V1, _, _), _), Plain), V1 < V )).
allowed(_, _, _, _).
comma_alone([tok(_, _, A), tok(_, _, B)|_]) :- memberchk(comma-_, A), \+ memberchk(conj-_, B).

% Short clauses on a noun.                       "a scheme based in Milan", "a report detailing costs"
join(_, short_passive, V, S, O) --> head(S, _), gap, adverbs, word(V, _, verb(part)), after_participle(O).
join(_, short_ing, V, S, O)     --> head(S, _), adverbs, word(V, _, verb(ing)), relative_rest(active, O).
% Who, which and that.                           "the cat that ran", "a bowl which Dakota won"
join(_, relative, V, S, O)        --> head(S, _), gap, word(_, W, rel), { memberchk(W, [who, which, that]) }, verb_group(K, V, _), relative_rest(K, O).
join(_, relative_object, V, S, O) --> head(O, _), gap, word(_, W, rel), { memberchk(W, [which, that, whom]) },
                                      subject(S, _), skipped, verb_group(active, V, _), no_object.
% Two predicates.                                "ran and won", "was built and opened", "to protect and serve"
join(_, and_verb, V, borrowed, O)    --> and, verb_group(K, V, _), rest(K, _, O).
join(_, and_passive, V, borrowed, O) --> and, adverbs, word(V, _, verb(part)), after_participle(O).
join(_, and_active, V, borrowed, O)  --> and, adverbs, word(V, _, verb(part)), rest(active, _, O).
join(_, and_base, V, borrowed, O)    --> and, adverbs, word(V, _, verb(base)), rest(active, _, O).
% A verb with a verb, and a purpose.             "began to run", "is said to be old"
join(_, to_verb, V, borrowed, O)    --> word(_, _, to), adverbs, word(V, _, verb(base)), rest(active, _, O).
join(_, to_verb, V, borrowed, O)    --> word(_, _, to), adverbs, word(V, _, be(base)), rest(be, _, O).
join(_, to_passive, V, borrowed, O) --> word(_, _, to), adverbs, word(_, _, be(base)), adverbs, word(V, _, verb(part)), rest(passive, _, O).
% Subordinate clauses with no subject.           "leaving the store, he ...", "by sending planes", "began employing"
join(B, ing, V, borrowed, O)      --> { opens(B) }, adverbs, word(V, _, verb(ing)), \+ peek(hyphen), rest(active, _, O).
join(before, opening, V, borrowed, O) --> adverbs, word(V, _, verb(part)), after_participle(O).

% A short passive has no object, but for "a platform called Swag Space".
after_participle(O)    --> adverbs, phrases, word(_, by, prep), object(O), { \+ time_word(O) }.
after_participle(none) --> no_object.
after_participle(O)    --> { b_getval(used, [V-_-_|_]), nb_getval(words, Ws), arg(V, Ws, W), memberchk(W, [called, named, titled, entitled, dubbed, nicknamed, renamed, elected, appointed]) }, object(O).

and --> word(_, _, conj).
and --> word(_, _, comma), word(_, _, conj).
and --> word(_, _, comma), ( { all } -> doubt_comma ; [] ).
doubt_comma --> { b_getval(used, [I-_-_|_]), used(I, comma, 0.9) }.

gap --> [].
gap --> word(_, _, comma).
gap --> brackets.

opens(before).
opens(tok(_, _, U)) :- member(C-S, U), ( memberchk(C, [comma, conj, prep, rel]) ; C = verb(_), S > 0.5 ), !.

%% borrow(+Actions, +Tokens, -Actions)
%  From left to right: the subject of the action before, or the object where
%  the verb says so ("allows owners to sell"), or else the subject after.
borrow(As, Ts, Out) :-
    map_list_to_pairs([act(_, V, _, _, _), V]>>true, As, Ps), keysort(Ps, Sorted), pairs_values(Sorted, L),
    lend(L, [], Ts, Out).

lend([], _, _, []).
lend([act(R, V, borrowed, O, X)|As], Done, Ts, Out) :- !,
    (   before(R, V, Done, Ts, S) -> Out = [act(R, V, S, O, X)|More], Done1 = [act(R, V, S, O, X)|Done]
    ;   \+ memberchk(R, [and_verb, and_passive, and_active, and_base]), member(act(_, _, S, _, _), As), integer(S)
    ->  Out = [act(R, V, S, O, X)|More], Done1 = [act(R, V, S, O, X)|Done]
    ;   Out = More, Done1 = Done ),
    lend(As, Done1, Ts, More).
lend([A|As], Done, Ts, [A|More]) :- lend(As, [A|Done], Ts, More).

before(R, V, [act(R1, V1, S1, O1, _)|Older], Ts, S) :-
    (   R == and_passive, \+ memberchk(R1, [passive, passive_by, passive_as, short_passive, and_passive, to_passive]) -> before(R, V, Older, Ts, S)
    ;   R == and_base, \+ base_verb(V1, Ts) -> before(R, V, Older, Ts, S)
    ;   memberchk(R, [to_verb, to_passive]), integer(O1), O1 > V1, O1 < V, nth1(V1, Ts, tok(_, W, _)), object_acts(W) -> S = O1
    ;   integer(S1), S = S1 ).

base_verb(V, Ts) :- nth1(V, Ts, tok(_, _, U)), memberchk(verb(base)-_, U).

object_acts(W) :-
    member(B, [allow, ask, help, enable, encourag, order, invit, want, requir, forc, caus, lead, led, teach, taught, tell, told, persuad, permit, expect, urg, advis]),
    sub_atom(W, 0, _, _, B), !.

% The verb is new, and no word is used as something else.
agrees(U, V, Seen) :-
    \+ memberchk(V-_-_, Seen),
    \+ ( member(I-C-_, U), member(I-D-_, Seen), C \== D ).

main :- current_prolog_flag(argv, Argv), ( memberchk(all, Argv) -> R = all ; R = plain ), nb_setval(rules, R),
    set_stream(user_input, encoding(utf8)), nb_setval(used, []),
    repeat, read_line_to_string(user_input, L),
    ( L == end_of_file -> ! ; answer(L), fail ).

answer(L) :-
    atom_json_dict(L, Ls, []),
    tokens(Ls, Ts), actions(Ts, As),
    findall([R, V, S, O, X], member(act(R, V, S, O, X), As), Out),
    json_write(current_output, Out, [width(0)]), nl.

%% tokens(+Json, -Tokens)
tokens(Ls, Ts) :-
    findall(tok(I, W, Us), ( nth1(I, Ls, [W0, Us0]), atom_string(W, W0),
                             findall(C-S, ( member([C0, S], Us0), term_to_atom(C, C0) ), Us) ), Ts).
