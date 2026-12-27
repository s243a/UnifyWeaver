% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Who did what to whom, as rules that are tried one after another, and an
% answer that always says which rule gave it or why none did.
%
% Part 1 turns a dependency parse into the same event/role facts that
% src/unifyweaver/grammar writes. Part 2 compares facts with a search and does
% not know which parser they came from.
%
% Input, written by from_spacy.py (S sentence, I word number, Q search):
%   word(S, I, Lower, Lemma, Pos)      link(S, Child, Name, Head)
%   type(S, I, place|time|money|org|person)      action(S, I, Row)
%   nation(S, I): a word such as "Iraqi" or "Nazi"
%   hit(S, side|thing, I)              asks(S, Q)
%   wants(Q, Row, side|thing|other, Roles)    kind(Q, Lemmas)
% or, from the bounded grammar:  g1(S, Fact)

:- module(fallback_rules, [answer/3, role/5, suggestion/3, pointed/2]).
:- use_module(library(lists)).
:- discontiguous fills/5.
% A word can have two possible heads when the facts come from from_reader.py, so a way up can meet itself.
:- table up/3, clause_head/3.
:- dynamic([user:word/5, user:link/4, user:type/3, user:action/3, user:hit/3,
            user:asks/2, user:wants/4, user:kind/2, user:g1/2,
            user:usually/3, user:unless/3, user:suggests/4, user:points/2, user:unsure/2, user:nation/2]).

w(S, I, Lower, Lemma, Pos) :- user:word(S, I, Lower, Lemma, Pos).
l(S, C, Name, H) :- user:link(S, C, Name, H).
lower(S, I, W) :- w(S, I, W, _, _).

% ---------------------------------------------------------------------------
% Part 1. fills(Rule, S, Event, Role, X): word X heads the phrase in that role.
% The rules are in the order they are tried. Each says how a sentence can put
% the same relation in different words.
% ---------------------------------------------------------------------------
rule_order([bounded_grammar, clause, two_objects, is_a, noun_action, helper_verb, name_inside,
            place_of_action, carried_out, name_before, received, its_own, unit_of]).

% The bounded grammar already gives roles.
fills(bounded_grammar, S, E, Role, X) :- user:g1(S, role(h1, E, Role, X)).

% 1. "Nike sponsors athletes", "Elections are overseen by the commission".
fills(clause, S, E, Role, X) :-
    verbal(S, E),
    (   subject(S, E, X, Voice), ( Voice = active -> Role = agent ; Role = theme ),
        \+ ( Voice = passive, l(S, _, dobj, E) )
    ;   l(S, X0, dobj, E), antecedent(S, X0, X), Role = theme
    ;   l(S, X, dative, E), \+ w(S, X, _, _, 'ADP'), Role = destination
    ;   around(S, E, E, Role, X)
    ;   l(S, O, dobj, E), around(S, O, E, Role, X), Role \== theme
    ).

% 2. "She was awarded an NSF fellowship": the subject receives, the object is given.
fills(two_objects, S, E, Role, X) :-
    verbal(S, E), l(S, O, dobj, E), subject(S, E, Who, passive),
    ( Role = destination, X = Who ; Role = theme, X = O ).

% 3. "Nike is a sponsor of the team", "Nike served as Nadal's sponsor".
fills(is_a, S, E, Role, X) :-
    nominal(S, E), w(S, E, _, Lemma, _), one_who(Lemma), stated_of(S, E, Who),
    (   Role = agent, X = Who
    ;   Role = theme, l(S, X, poss, E)
    ).

% 4. "HRW's report on Egypt", "training of clergy", "exports from India".
fills(noun_action, S, E, Role, X) :-
    nominal(S, E),
    (   l(S, X, poss, E), Role = agent
    ;   l(S, X, compound, E), Role = theme, \+ ( whose(S, X), aimed_at(S, E, _) )     % "the US occupation of ..."
    ;   around(S, E, E, Role, X)
    ;   about(S, E, X), Role = theme
    ).

% 5. "Nike has endorsement deals with athletes", "the seminary provided training
%    for clergy": the verb only helps, and the action is a noun.
fills(helper_verb, S, E, Role, X) :-
    nominal(S, E), carrier(S, E, N), l(S, N, Link, V), memberchk(Link, [dobj, nsubjpass]),
    w(S, V, _, Help, _), helper(Help),
    (   Link = dobj, subject(S, V, X, active), Role = agent
    ;   around(S, V, V, Role, X), Role \== theme
    ;   N \== E, around(S, N, E, Role, X)
    ;   member(P, [N, V]), about(S, P, X), Role = theme
    ).

% 6. "NSF fellowships": the name in front of the thing says whose it is.
fills(name_inside, S, E, agent, X) :-
    ( verbal(S, E) ; nominal(S, E) ),
    member(R, [clause, two_objects]), fills(R, S, E, theme, T),
    l(S, X, compound, T), w(S, X, _, _, 'PROPN'),
    \+ ( user:hit(S, side, T), user:hit(S, side, X) ).       % one name: "invaded the Gaza Strip" isn't Gaza acting

% 7. "sold cars under its own marque in Australia": the parser hung "in Australia" on "marque", but
%    "in" and "across" with a place can go with the action too, so that is a second reading.
fills(place_of_action, S, E, place, X) :-
    verbal(S, E), user:type(S, X, place), l(S, X, pobj, P), lower(S, P, W), takes(W, action, place, place),
    l(S, P, prep, N), N \== E, up(S, N, E).

% The next five read an action that is a noun, which verbs, names and pronouns around it complete. They were
% written from the sentences that ../who_did_what left without an answer.

% 8. "The US imposed sanctions on Iran", "Goldman filed a lawsuit against Disney", "the blockade imposed by
%    the coalition", "Germany has troops serving in Kosovo". Only verbs that do the action count:
%    "condemned the invasion" leaves open who invaded.
fills(carried_out, S, E, Role, X) :-
    nominal(S, E), act(S, E, N, V, Link), w(S, V, _, Does, _), ( carries(Does) ; Link \== acl, helper(Does) ),
    (   Link = dobj, subject(S, V, X, active), Role = agent
    ;   Link \== dobj, l(S, By, agent, V), l(S, X, pobj, By), Role = agent
    ;   member(H, [V, N]), aimed_at(S, E, H, X), Role = theme
    ;   around(S, V, V, Role, X), memberchk(Role, [destination, place])
    ).
fills(carried_out, S, E, Role, X) :-
    nominal(S, E), l(S, V, acl, E), \+ planned_verb(S, V), around(S, V, V, Role, X), memberchk(Role, [destination, place]).

% 9. "The Iraqi invasion of Kuwait", "Turkish troops", "a Nintendo lawsuit against a shop", "the Saudi-led blockade".
%    A plain name in front acts only when the noun has its target elsewhere: "the Iran sanctions" are not Iran's.
fills(name_before, S, E, agent, X) :-
    nominal(S, E),
    (   l(S, X, amod, E), user:nation(S, X)
    ;   l(S, X, compound, E), whose(S, X), ( aimed_at(S, E, _) ; around(S, E, E, Role, _), memberchk(Role, [destination, place]) )
    ;   l(S, Led, amod, E), lower(S, Led, led), l(S, X, Name, Led), memberchk(Name, [npadvmod, compound, nmod])
    ).

% 10. "Kenya received a loan from Japan", "$100 million in funding from SoftBank", "criticism from neighbours".
%     Whoever receives it does not act.
fills(received, S, E, Role, X) :-
    nominal(S, E), act(S, E, N, V, dobj), w(S, V, _, Gets, _), receives(Gets),
    (   subject(S, V, X, active), member(Role, [theme, destination])
    ;   member(H, [N, V]), comes_from(S, E, H, X), Role = agent
    ).
fills(received, S, E, agent, X) :- nominal(S, E), comes_from(S, E, E, X).

% 11. "Saudi Arabia ended its blockade", "the Netherlands extended their bombings of ISIL".
fills(its_own, S, E, agent, X) :-
    nominal(S, E), l(S, Its, poss, E), lower(S, Its, W), memberchk(W, [its, their, his, her]),
    act(S, E, _, V, Link), subject(S, V, X, Voice), memberchk(Link-Voice, [dobj-active]).

% 12. "A wholly owned subsidiary of Vodafone": the whole does it to the part.
fills(unit_of, S, E, Role, X) :-
    l(S, E, amod, Unit), ends_in_ed(S, E), w(S, Unit, _, Lemma, _), unit(Lemma),
    (   l(S, Of, prep, Unit), lower(S, Of, W), memberchk(W, [of, by]), l(S, X, pobj, Of), Role = agent
    ;   Role = theme, ( unit_named(S, Unit, X) -> true ; X = Unit )
    ).

% The verb V that takes the noun action E, N being the noun it takes: "sanctions", "sanctions and bans",
% "$19 million in aid".
act(S, E, N, V, Link) :- carrier(S, E, N), taken(S, N, V, Link).
act(S, E, N, V, Link) :- l(S, E, conj, N), nominal(S, N), taken(S, N, V, Link).
act(S, E, N, V, Link) :- in_money(S, E, N), taken(S, N, V, Link).
act(S, E, N, V, dobj) :- in_money(S, E, V), verbal(S, V), l(S, N, dobj, V), user:type(S, N, money).
taken(S, N, V, Link) :- l(S, N, Link, V), memberchk(Link, [dobj, nsubjpass]).
taken(S, N, V, acl) :- l(S, V, acl, N), ends_in_ed(S, V).
in_money(S, E, H) :- l(S, E, pobj, P), lower(S, P, W), memberchk(W, [in, of, worth]), l(S, P, prep, H),
                     ( user:type(S, H, money) ; verbal(S, H) ).

carries(V) :- memberchk(V, [impose, launch, file, bring, enact, introduce, announce, maintain, initiate, begin, start,
                            stage, wage, mount, lead, commit, enforce, extend, end, lift, join, place, levy, apply, institute,
                            continue, order, perform, undertake, execute, renew, resume, grant, award, send, deploy, station,
                            dispatch, give, provide, offer, make, conduct, carry, issue]).
receives(V) :- memberchk(V, [receive, get, face, suffer, undergo, raise, secure, obtain, attract, win, accept, see]).
unit(L) :- memberchk(L, [subsidiary, division, unit, arm, affiliate, brand, branch, company]).
unit_named(S, U, X) :- l(S, U, attr, V), subject(S, V, X, active).
unit_named(S, U, X) :- l(S, U, appos, X).
unit_named(S, U, X) :- l(S, U, conj, N), unit_named(S, N, X).

% A name or a nation's adjective can say whose action it is.
% "Gulf War invasion of Kuwait" is a title and not an actor, so a name has to be a place, a body or a person.
whose(S, X) :- user:nation(S, X), !.
whose(S, X) :- w(S, X, _, _, 'PROPN'), ( user:type(S, X, T), memberchk(T, [place, org, person]) ; user:hit(S, side, X) ), !.

% What the noun action is aimed at. "Against" and "on" don't show a target for help or protection.
aimed_at(S, E, X) :- aimed_at(S, E, E, X).
aimed_at(S, E, H, X) :-
    l(S, P, prep, H), lower(S, P, W), l(S, X, pobj, P), \+ ( user:type(S, X, T), memberchk(T, [time, money]) ),
    ( W = of, H == E -> true ; memberchk(W, [on, against, toward, towards]), \+ shields(S, E) ).
comes_from(S, E, H, X) :- l(S, P, prep, H), lower(S, P, from), l(S, X, pobj, P), \+ user:type(S, X, time), \+ shields(S, E).
shields(S, E) :- w(S, E, _, L, _), memberchk(L, [protection, defense, defence, support, aid, assistance, help, liberation,
                                              independence, recognition, protector, defender, supporter]).
planned_verb(S, V) :- l(S, To, aux, V), lower(S, To, to).

verbal(S, E) :- w(S, E, _, _, P), memberchk(P, ['VERB', 'AUX']).
nominal(S, E) :- w(S, E, _, _, P), memberchk(P, ['NOUN', 'PROPN']).

% "Receive" and "get" are not among them: whoever gets a loan doesn't lend (rule 10).
helper(V) :- memberchk(V, [provide, offer, have, hold, sign, give, make, do, conduct,
                           carry, run, include, deliver, publish, issue]).
one_who(Lemma) :- member(End, [er, or]), sub_atom(Lemma, _, 2, 0, End), !.

% The noun that carries the action: "deals" in "endorsement deals".
carrier(_, E, E).
carrier(S, E, N) :- l(S, E, compound, N).

stated_of(S, E, Who) :- l(S, E, attr, V), subject(S, V, Who, active).
stated_of(S, E, Who) :- l(S, E, pobj, P), lower(S, P, as), l(S, P, prep, V), subject(S, V, Who, _).

about(S, H, X) :- l(S, P, prep, H), lower(S, P, W), memberchk(W, [on, with, about]), l(S, X, pobj, P).

% Prepositions as words with typed arguments, John's idea: "across" has an action on its left and
% a place on its right. "In" takes several types, and the type on its right settles the role, so
% "in 2010" can't be a place. thing is a common noun, whose type is not known here.
% A preposition can also hang on a noun, so a role found this way is a candidate and not the only reading.
%   takes(Word, Left, Right, Role)
% The order is the order they are tried in. For "in", John puts place before time, because time has
% "during" as a word of its own.
takes(across,     action, place, place).     takes(across,     action, thing, place).
takes(throughout, action, place, place).     takes(throughout, action, thing, place).
takes(throughout, action, time,  time).
takes(within,     action, place, place).     takes(within,     action, thing, place).
takes(within,     action, time,  time).
takes(in,         action, place, place).     takes(in,         action, thing, place).
takes(in,         action, org,   place).     takes(in,         action, time,  time).
takes(at,         action, place, place).     takes(at,         action, thing, place).
takes(at,         action, org,   place).     takes(at,         action, time,  time).
takes(during,     action, time,  time).      takes(during,     action, thing, time).
takes(W, action, T, destination) :- member(W, [to, for, into]), member(T, [place, org, person, thing]).
takes(W, action, time, time) :- member(W, [to, for, from, by]).
takes(from,       action, T, source) :- member(T, [place, org, person, thing]).
takes(by,         passive, T, agent) :- member(T, [place, org, person, thing]).
takes(through,    passive, T, agent) :- member(T, [org, person]).
takes(of,         noun_action, T, theme) :- member(T, [place, org, person, thing]).

around(S, Head, E, Role, X) :-
    l(S, P, Kind, Head), memberchk(Kind, [prep, agent, dative]), l(S, X, pobj, P),
    lower(S, P, W), type(S, X, Right), takes(W, Left, Right, Role), is_left(Left, Kind, S, E).

type(S, X, T) :- ( user:type(S, X, T0) -> T = T0 ; T = thing ).

is_left(action, _, _, _).
is_left(noun_action, _, S, E) :- nominal(S, E).
is_left(passive, agent, _, _) :- !.
is_left(passive, _, S, E) :- ( nominal(S, E) ; subject(S, E, _, passive) ), !.

% The subject, borrowed along "and" and "to" when the verb has none of its own.
subject(S, V, X, Voice) :- subject(S, V, 6, X, Voice).
subject(S, V, _, X, Voice) :-
    l(S, X0, Name, V), memberchk(Name-Voice, [nsubj-active, csubj-active, nsubjpass-passive]), !,
    antecedent(S, X0, X).
subject(S, V, _, X, Voice) :-
    l(S, V, Name, X), memberchk(Name, [acl, relcl]), nominal(S, X), !,
    ( ends_in_ed(S, V) -> Voice = passive ; Voice = active ).
subject(S, V, _, X, active) :-          % "sent a mission to monitor": the mission monitors
    l(S, V, Name, U), memberchk(Name, [xcomp, advcl]), l(S, To, aux, V), lower(S, To, to),
    w(S, U, _, Sent, _), memberchk(Sent, [send, accredit, invite, ask, allow, enable, help]),
    l(S, X, dobj, U), !.
subject(S, V, N, X, Voice) :-
    N > 0, l(S, V, Name, U), memberchk(Name, [conj, xcomp, advcl, pcomp, ccomp, prep]),
    N1 is N - 1, subject(S, U, N1, X, Voice).

ends_in_ed(S, V) :- lower(S, V, W), member(End, [ed, en]), sub_atom(W, _, 2, 0, End), !.

antecedent(S, X0, X) :-
    lower(S, X0, W), memberchk(W, [which, that, who, whom]), clause_head(S, X0, X), !.
antecedent(_, X, X).
clause_head(S, I, X) :- l(S, I, relcl, X).
clause_head(S, I, X) :- l(S, I, Name, H), Name \== relcl, clause_head(S, H, X).

%% role(+S, +Event, ?Role, ?X, ?Rule)
%  Every candidate for a role, in the order of the rules, John's idea of falling back within a
%  sentence. If "in 2010" doesn't fit, Prolog backtracks to "across Australia", and if no word that
%  one rule offers fits, to the next rule. Nothing found first shuts out what comes later.
role(S, E, Role, X, Rule) :-
    member(Role, [agent, theme, destination, source, place, time]),
    rule_order(Order), member(Rule, Order), fills(Rule, S, E, Role, X).

% ---------------------------------------------------------------------------
% Part 2. The answer for one sentence and its search.
% ---------------------------------------------------------------------------

%% answer(+S, -Answer, -Why)
%  These are kinds of evidence for ranking, not proved facts.
%  match      every condition is filled. Why lists the rules used, and name_on_trust
%             when the other side is a name whose kind was not checked.
%  partial    Why says what is missing, or only_planned.
%  mismatch   a hint against: the relation is there the other way round (both ways can be
%             true), or the sentence denies it.
%  unknown    no rule connects the words.
answer(S, Answer, Why) :-
    member(Answer, [match, partial, mismatch]),
    user:action(S, E, Row), user:asks(S, Q),
    judge(Answer, S, Q, Row, E, Why), !.
answer(_, unknown, no_rule_connects_them).

judge(match, S, Q, Row, E, Rules) :-
    connected(S, Q, Row, E, X, R1), status(S, E, no_sign_against),
    other_side(S, Q, Row, E, X, Y, R2), named(S, Y), right_kind(S, Q, Y, Trust),
    sort([R1, R2 | Trust], Rules).
judge(partial, S, Q, Row, E, Why) :-
    connected(S, Q, Row, E, X, _), status(S, E, Status), Status \== denied,
    (   Status == planned
    ->  Why = only_planned
    ;   other_side(S, Q, Row, E, X, Y, _)
    ->  lower(S, Y, W), ( named(S, Y) -> Why = other_kind(W) ; Why = who_is(W) )
    ;   by_default(S, Q, E, Kind)
    ->  Why = assumed(Kind)
    ;   Why = other_side_not_stated
    ).
judge(mismatch, S, Q, Row, E, Why) :-
    (   status(S, E, denied), surely_connected(S, Q, Row, E), Why = denied
    ;   reversed(S, Q, Row, E, Role), Why = other_way_round(Role)
    ).

% The searched name and the thing are both in roles the search allows.
connected(S, Q, Row, E, X, Rule) :-
    user:wants(Q, Row, side, Roles), role(S, E, Role, X, Rule), memberchk(Role, Roles), holds(S, side, X),
    ( user:wants(Q, Row, thing, Things), Things \== []
    -> role(S, E, T, Y, _), memberchk(T, Things), holds(S, thing, Y)
    ;  true ).

% A denial speaks against a sentence only when no required role rests on an unsure link (from_reader.py).
surely_connected(S, Q, Row, E) :-
    user:wants(Q, Row, side, Roles), role(S, E, Role, X, _), memberchk(Role, Roles), surely_holds(S, side, X),
    ( user:wants(Q, Row, thing, Things), Things \== []
    -> role(S, E, T, Y, _), memberchk(T, Things), surely_holds(S, thing, Y)
    ;  true ), !.
surely_holds(S, What, X) :- \+ user:unsure(S, X), user:hit(S, What, I), \+ user:unsure(S, I), up(S, I, X), !.

other_side(S, Q, Row, E, X, Y, Rule) :-
    user:wants(Q, Row, other, Roles), role(S, E, Role, Y, Rule), memberchk(Role, Roles), Y \== X.

% Nobody is named, but the search's kind is the usual one (defaults.pl). It stays an assumption.
by_default(S, Q, E, Kind) :-
    w(S, E, _, Verb, _), role(S, E, theme, T, _), inside(S, T, I), w(S, I, _, Thing, _),
    user:usually(Verb, Thing, Kind), user:kind(Q, Kinds), memberchk(Kind, Kinds),
    \+ ( user:unless(Verb, Thing, Word), inside(S, T, J), w(S, J, _, Word, _) ), !.

named(S, Y) :- w(S, Y, W, _, Pos), ( Pos == 'PROPN' -> true ; \+ pronoun(W) ).      % "the US" is not "us"
pronoun(W) :- memberchk(W, [it, they, he, she, them, who, which, that, we, this, these, those, him, her,
                            us, i, you, its, their, his, both]).

% A plain noun has to be the kind that was asked for. The kind of a name is not known here.
right_kind(S, _, Y, [name_on_trust]) :- ( w(S, Y, _, _, 'PROPN') ; user:nation(S, Y) ), !.
right_kind(S, Q, Y, []) :-
    user:kind(Q, Kinds), inside(S, Y, I), w(S, I, _, Lemma, _), memberchk(Lemma, Kinds), !.

% The searched name itself is the one acting, where the search has it on the receiving end, or the
% reverse. "A mission in Liberia" acting does not count as Liberia acting.
reversed(S, Q, Row, E, Role) :-
    user:wants(Q, Row, side, Roles), role(S, E, Role, X, _), \+ memberchk(Role, Roles),
    \+ user:unsure(S, X),                      % from_reader.py: a link that is one of two, or a pronoun's noun
    is_the_name(S, X), opposite(Role, Other), memberchk(Other, Roles),
    \+ ( role(S, E, R, Y, _), memberchk(R, Roles), holds(S, side, Y) ).
opposite(agent, theme).         opposite(theme, agent).
opposite(agent, destination).   opposite(agent, place).
opposite(source, destination).  opposite(source, place).
opposite(destination, agent).   opposite(destination, source).

is_the_name(S, X) :- user:hit(S, side, X), !.
is_the_name(S, X) :- user:hit(S, side, I), l(S, I, compound, X), !.

% No sign against it is not the same as a stated fact.
status(S, E, Status) :-
    (   ( l(S, _, neg, E) ; not_carried_out(S, E) ) -> Status = denied
    ;   ( user:g1(S, event(h1, E, _, intended))
        ; l(S, A, aux, E), lower(S, A, M), memberchk(M, [will, would, could, may, might, should, shall])
        ; l(S, E, Name, P), memberchk(Name, [xcomp, acl]), w(S, P, _, Lemma, _), planning(Lemma)
        ; nominal(S, E), act(S, E, _, V, _), w(S, V, _, Does, _), carries(Does), \+ memberchk(Does, [end, lift, extend]),
          ( l(S, A, aux, V), lower(S, A, M), memberchk(M, [will, would, could, may, might, should, shall])
          ; l(S, V, xcomp, P), w(S, P, _, Lemma, _), planning(Lemma) ) )
    ->  Status = planned
    ;   Status = no_sign_against
    ).
% "Would not impose sanctions", "neither Hungary nor Serbia joined the blockade". Whoever doesn't end a blockade still has one.
not_carried_out(S, E) :-
    nominal(S, E), act(S, E, _, V, _), w(S, V, _, Does, _), ( carries(Does) ; helper(Does) ), \+ memberchk(Does, [end, lift, extend]),
    ( l(S, _, neg, V) ; subject(S, V, X, active), l(S, No, _, X), lower(S, No, W), memberchk(W, [no, neither]) ), !.
planning(L) :- memberchk(L, [plan, intend, hope, aim, propose, expect, agree, want, seek, try, goal]).

% ---------------------------------------------------------------------------
% Part 3. When every rule fails. suggests(S, By, E, X): By (attention, or nearness to compare with)
% puts X among the five words closest to the action E. A suggestion is only a place to look.
% ---------------------------------------------------------------------------

%% suggestion(+S, +By, -Kept)
%  plain    the searched name is suggested for the action.
%  checked  and Prolog finds nothing against it: its place in the sentence allows the role the
%           search wants, the action isn't denied, and the other side, also suggested, is a name
%           or the kind that was asked for.
suggestion(S, By, checked) :-
    user:asks(S, Q), user:action(S, E, Row), \+ status(S, E, denied),
    user:suggests(S, By, E, X), user:hit(S, side, X), user:wants(Q, Row, side, Roles), may_have(S, X, Roles),
    user:suggests(S, By, E, Y), \+ user:hit(S, side, Y), \+ user:hit(S, thing, Y), \+ user:action(S, Y, _),
    nominal(S, Y), named(S, Y), right_kind(S, Q, Y, _), user:wants(Q, Row, other, Others),
    may_have(S, Y, Others), !.
suggestion(S, By, plain) :-
    user:action(S, E, _), user:suggests(S, By, E, X), user:hit(S, side, X), !.

%% pointed(+S, -Kept)
%  The same check for a model that read the question and the sentence together and pointed at word X
%  as the answer (qa.py): X is a name or the kind asked for, and is neither the searched name nor
%  only a pronoun, and the action isn't denied.
pointed(S, checked) :-
    user:points(S, X), user:asks(S, Q), nominal(S, X), named(S, X), \+ user:hit(S, side, X),
    right_kind(S, Q, X, _), \+ ( user:action(S, E, _), status(S, E, denied) ), !.
pointed(_, not_kept).

% The role that a word's own place in the sentence shows, if it shows one, is among Roles.
may_have(S, X, Roles) :- top(S, X, T), ( shows(S, T, Role) -> memberchk(Role, Roles) ; true ).

top(S, X, T) :- l(S, X, Name, H), memberchk(Name, [compound, poss, amod, nmod]), nominal(S, H), !, top(S, H, T).
top(_, X, X).

shows(S, X, Role) :- l(S, X, pobj, P), lower(S, P, W), sign(W, Role).
shows(S, X, agent) :- l(S, X, nsubj, _).
shows(S, X, theme) :- l(S, X, Name, _), memberchk(Name, [dobj, nsubjpass]).
sign(W, Role) :- member(Role-Words, [place-[in, at, within, across, throughout], destination-[to, for, into],
                                     source-[from], agent-[by, through], theme-[of, on, about, with]]),
                 memberchk(W, Words).

% A hit counts inside a phrase, but not in a clause that hangs off it.
holds(S, What, X) :- user:hit(S, What, I), up(S, I, X), !.
inside(S, X, I) :- w(S, I, _, _, _), up(S, I, X).
up(_, X, X).
up(S, I, X) :- l(S, I, Name, H), \+ memberchk(Name, [relcl, acl, advcl]), H \== I, up(S, H, X).
