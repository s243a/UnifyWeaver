% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
% occurrences.pl: which occurrence of an event does a date or a length belong to? A practice prototype. Nothing else loads it, and the rules of
% ../date_filter/times.pl and ../how_long/lengths.pl are loaded and not changed.
%
%   "She obtained a diploma in music in 1987 and a higher diploma in law in 2003."     two occurrences under one verb
%   "The museum opened in 2015, and the opening drew a crowd."                     probably two mentions of one occurrence
%
%   occurs(S, V, What, Os)     the occurrences under verb V: occ(Id, First, Last, Dates). Id is V-K, the K-th one under that verb
%   asked(Q, S, V, Words, What, Reading)   Words: the words of the sentence that say which event is meant. What: when(From, To) or lasted(Way, Years)
%                              Reading: any    was it so for any of the described events that the sentence tells of?
%                                       this   was it so for the one that is meant? Where several fit and they differ, that is open
%                                       ever   did it ever happen then, told here or not?
%   reply(S, V, Words, What, Reading, State, Why)
%                              for, against, contradiction, silent (no date for it, or too rough) or unclear (a date, and no telling whose)
%   same_event(S, V, N)        declared by the caller: the noun N tells of the same event as the verb V. None comes with this file
%
% A contradiction needs both signs for ONE occurrence, and that two mentions are one event is a guess that grammar can't settle. So a contradiction is
% only reported on a declared same_event, and it says so. Without one, two likely mentions that disagree are unclear.
% The place of a word is where a mention was read and not the name of the event: two mentions of one event share its Id.
:- consult('../how_long/lengths.pl').
:- use_module(library(aggregate)).
:- dynamic asked/6, mark_policy/3, same_event/3.
:- discontiguous asked/6, same_event/3.

% ---- 1. Dates and lengths with the place where they stand: found(What, S, V, Rule, P, E, Value) --------------------------------------
% The links are those of today's rules, asked one by one. P is the word that ties it to the rest, and E its last word.
found(when(_, _), S, V, own, P, E, K) :- phrase(S, P, K0, R), on_verb(S, P, V), \+ w(S, P, of), lasts(S, V, K0, own(R), K1), extent(S, P, E0), listed(S, P, E0, K1, E, K).
found(when(_, _), S, V, noun, P, E, K) :- phrase(S, P, K0, R), \+ w(S, P, of), up(S, P, N), thing(S, N), climb(S, N, V, 3), lasts(S, V, K0, noun(R), K1), turning_point(S, N, V, K1, K2), extent(S, P, E0), listed(S, P, E0, K2, E, K).
found(when(_, _), S, V, as_of, 0, 0, K) :- as_of(S, V, K, _).
found(when(_, _), S, V, later, 0, 0, K) :- later(S, V, K, _).
found(when(_, _), S, V, named, 0, 0, K) :- named(S, V, K, _).
found(when(_, _), S, V, front, 0, 0, K) :- in_front(S, V, K, _).
found(when(_, _), S, V, life, 0, 0, K) :- life(S, V, K, _).
found(lasted(_, _), S, V, own, P, E, L) :- length(S, P, L, _), on_verb(S, P, V), \+ w(S, P, of), extent(S, P, E).
found(lasted(_, _), S, V, noun, P, E, L) :- length(S, P, L, R), R \= range, \+ w(S, P, of), up(S, P, N), thing(S, N), climb(S, N, V, 3), extent(S, P, E).
found(lasted(_, _), S, V, bracket, 0, 0, L) :- lasted(S, V, L, bracket).
found(lasted(_, _), S, V, inside, 0, 0, L) :- lasted(S, V, L, inside(_)).
found(lasted(_, _), S, V, front, 0, 0, L) :- lasted(S, V, L, front(_)).
thing(S, N) :- word(S, N, _, P, _, _), memberchk(P, [noun, propn, num, adj]).
on_verb(S, P, V) :- up(S, P, V).
on_verb(S, P, V) :- joined(S, P, P1), up(S, P1, V), verb(S, V).
% "in Paris from 1961 to 1963 and in Rome from 1964 to 1970": the parser ties "in Rome" to the first "to".
on_verb(S, P, V) :- up(S, P, P1), word(S, P1, _, adp, conj, P2), small_words(S, P2, V, 4), verb(S, V).
small_words(S, I, V, K) :- K > 0, word(S, I, _, adp, _, _), up(S, I, H), ( H = V -> true ; K1 is K-1, small_words(S, H, V, K1) ).
% "from its founding in 1962 until its sale in 1987": the dates are those of the founding and the sale, and say when the event began and ended.
turning_point(S, N, V, in(A, B), K) :- path(S, N, V, I), w(S, I, W), word(S, I, _, adp, _, _), memberchk(W, [until, till, since, from]), !, ( memberchk(W, [since, from]) -> K = starts(A) ; K = ends(A, B) ).
turning_point(_, _, _, K, K).
path(S, N, V, I) :- up(S, N, I0), I0 \= V, ( I = I0 ; path(S, I0, V, I) ).
% A list of dates, "in 1962 and 1964", is heard whole: today's rules read only the first. It was so at each of them, and whether that is one event
% or several can't be told from the list, so it stays one entry. "In 1962 or 1964" says that it was one of them, and not which.
listed(S, P, E0, in(A, B), E, either([in(A, B), in(A2, B2)])) :- w(S, P, W), memberchk(W, [in, on, during, at]), C is E0+1, w(S, C, or), F is E0+2, once(date(S, F, E, A2, B2)), !.
listed(S, P, E0, in(A, B), E, several([in(A, B)|Ks])) :- w(S, P, W), memberchk(W, [in, on, during, at]), more_dates(S, E0, Ks, E), Ks \== [], !.
listed(_, _, E, K, E, K).
more_dates(S, E0, [in(A, B)|Ks], E) :- C is E0+1, w(S, C, W), ( W = ',', C1 is C+1, w(S, C1, and) -> F is C+2 ; memberchk(W, [and, ',', '&']), F is C+1 ), ( w(S, F, the) -> F1 is F+1 ; F1 = F ), once(date(S, F1, L, A, B)), !, more_dates(S, L, Ks, E).
more_dates(_, E, [], E).

% The last word of a date or a length that starts at P: "from 1995 to 1999", "for more than ten years".
extent(S, P, E) :- findall(X, ( ( date(S, F, X, _, _) ; w(S, X, W), unit(W, _), F = X ), F >= P, F =< P+6 ), Xs), Xs \== [], !, min_list(Xs, E0), further(S, P, E0, E).
extent(_, P, P).
further(S, P, E0, E) :- C is E0+1, w(S, C, W), ( memberchk(W, [to, until, till, through, '–', '-', '—']) ; W = and, w(S, P, between) ), N is E0+2, M is E0+7, findall(X, ( date(S, F, X, _, _), F >= N, F =< M ), Xs), Xs \== [], !, min_list(Xs, E).
further(_, _, E, E).

% A LIMIT: this keeps today's order of the rules, where the first one that finds something is heard and the ones after it aren't. So it doesn't show
% all signed findings; ../evidence_controls/beside/witness.pl does. What hangs on the verb and what hangs on its nouns are heard together, because the parser ties the first of two
% dates to the one and the second to the other. Each later rule is only heard where the ones before it find nothing.
heard(What, S, V, Ds) :- order(What, Rs), member(R, Rs), findall(d(P, E, K), ( member(G, R), found(What, S, V, G, P, E, K) ), Ds0), Ds0 \== [], !, sort(Ds0, Ds).
order(when(_, _), Rs) :- Rs = [[own], [as_of], [later], [noun], [front], [named], [life]].
order(lasted(_, _), [[own], [noun], [bracket], [inside], [front]]).
dates(What, S, V, Ds) :- heard(What, S, V, Ds0), ( once(found(What, S, V, own, _, _, _)) -> findall(d(P, E, K), found(What, S, V, noun, P, E, K), Ds1), append(Ds0, Ds1, Ds2), sort(Ds2, Ds) ; Ds = Ds0 ).

% ---- 2. Occurrences ------------------------------------------------------------------------------------------------------------------------
% A joining word or a comma between two dates starts a new occurrence: "a diploma in 1987 | and a higher one in 2003". With nothing between them,
% "from 12 in 1990 to 50 in 1995", both dates are of one occurrence, and so are they with an "or". A date before the verb is shared by all.
occurs(S, V, What, Os) :- dates(What, S, V, Ds), findall(d(P, E, K), ( member(d(P, E, K), Ds), P > V ), After), findall(d(P, E, K), ( member(d(P, E, K), Ds), P =< V ), Before), shared(Before, S, Shared),
    First is V+1, ( After = [] -> aggregate_all(max(I), w(S, I, _), End), Os = [occ(V-1, First, End, Shared)] ; split(After, S, V, 1, First, Shared, Os) ).
% "In 1990 and in 1995 she won": two in front that are joined are a list, as in "in 1990 and 1995".
shared([d(_, E, in(A, B)), d(P2, E2, in(A2, B2))|Ds], S, Ks) :- P2 =:= E+2, C is E+1, w(S, C, W), memberchk(W, [and, ',']), !, shared([d(P2, E2, several([in(A, B), in(A2, B2)]))|Ds], S, Ks).
shared([d(_, _, K)|Ds], S, [K|Ks]) :- shared(Ds, S, Ks).
shared([], _, []).
split([D|Ds], S, V, N, First, Shared, [occ(V-N, First, Last, Ks)|Os]) :- one_occurrence(Ds, D, S, First, Mine, Rest, Last), findall(K, member(d(_, _, K), Mine), Ks0), append(Shared, Ks0, Ks),
    ( Rest = [] -> Os = [] ; N1 is N+1, First1 is Last+1, split(Rest, S, V, N1, First1, Shared, Os) ).
one_occurrence([], D, S, First, [D], [], Last) :- D = d(_, E, _), tail(S, First, E, Last).
one_occurrence([D2|Ds], D, S, First, [D|Mine], Rest, Last) :- D = d(_, E, _), D2 = d(P2, _, _), ( joint(S, First, E, P2, J) -> Mine = [], Rest = [D2|Ds], Last = J ; one_occurrence(Ds, D2, S, First, Mine, Rest, Last) ).
% "printed in 1981, its first atlas, and in 1985 ...": a comma right after a date that comes before its thing isn't the joint.
joint(S, First, E, P2, J) :- \+ ( between(E, P2, O), w(S, O, or) ), findall(I, ( between(E, P2, I), I > E, I < P2, w(S, I, W), memberchk(W, [and, but, then, ',', ';']) ), Is), Is = [I1|More],
    ( More \== [], I1 =:= E+1, w(S, I1, ','), \+ ( between(First, E, X), content(S, X) ), member(J, More), \+ \+ ( between(I1, J, Y), content(S, Y) ) -> true ; J = I1 ).
% The last one runs to its date, and on to the next comma, joining word or verb. "in 1985, its first guide": past the comma if it has no thing yet.
tail(S, First, E, Last) :- ( \+ ( between(First, E, X), content(S, X) ), C is E+1, w(S, C, ',') -> From = C ; From = E ), run(S, From, Last).
run(S, I, Last) :- N is I+1, ( w(S, N, W), \+ memberchk(W, [and, or, but, then, ',', ';', '.']), \+ verb(S, N) -> run(S, N, Last) ; Last = I ).
% The words that tell one occurrence from another: no verbs, small words or dates.
content(S, I) :- word(S, I, _, P, _, _), memberchk(P, [noun, propn, num, adj]), \+ ( date(S, F, L, _, _), I >= F, I =< L ).

% Which of them is meant? Each that has all the asked words that any of them has. One with no words of its own, "and again in 2007", is the same
% kind of event as the one before it.
meant(S, Words, Os, Meant) :- findall(W, ( member(I, Words), content(S, I), member(occ(_, A, B, _), Os), I >= A, I =< B, w(S, I, W) ), Ws), findall(O, ( member(O, Os), fits_words(S, O, Ws) ), Ms),
    ( Ms \== [] -> Meant = all(Ms) ; Meant = split ).
fits_words(S, occ(_, A, B, _), Ws) :- findall(W, ( between(A, B, I), content(S, I), w(S, I, W) ), Own), ( Own == [] -> true ; subtract(Ws, Own, []) ).
% Something joined on after the last date has none of its own: "a bakery in 1971 and a newspaper", asked about the newspaper.
undated(S, V, Words, Os) :- last(Os, occ(_, _, Last, _)), C is Last+1, D is Last+2, ( w(S, C, W) ; w(S, C, ','), w(S, D, W) ), memberchk(W, [and, or]), member(I, Words), I > Last, content(S, I), \+ ( member(J, Words), J > V, J =< Last, content(S, J) ), !.

% ---- 3. Two mentions of one event -----------------------------------------------------------------------------------------------------------
% "It opened in 2015, and the opening was in 2016": a noun made from the verb, right after "the", "this" or "its", outside the verb's own words.
% LIKELY the same event, and no more than that, if nothing in the sentence offers another one: no word of its own that the first mention doesn't have
% ("the opening of the cafe", "its release in France"), no second such noun, no other thing that does something, and the verb only once.
likely_same(S, V, N) :- verb(S, V), w(S, V, W), nominal(S, V, N), \+ ( nominal(S, V, N2), N2 \= N ), \+ ( verb(S, V2), V2 \= V, w(S, V2, W) ), \+ other_thing(S, V, N),
    N1 is N+1, \+ ( own_words(S, N1, Ys), member(Y, Ys), \+ same_word_near(S, V, Y) ).
nominal(S, V, N) :- w(S, V, W), word(S, N, X, noun, _, _), N \= V, made_from(W, X), \+ climb(S, N, V, 6), D is N-1, w(S, D, Det), memberchk(Det, [the, this, that, its, his, her, their]).
other_thing(S, V, N) :- word(S, M, _, P, D, H), memberchk(P, [noun, propn]), memberchk(D, [nsubj, nsubjpass]), M \= N, H \= V.
own_words(S, I, Ys) :- ( w(S, I, W), W \== ',', \+ verb(S, I) -> I1 is I+1, ( content(S, I) -> Ys = [I|T] ; Ys = T ), own_words(S, I1, T) ; Ys = [] ).
same_word_near(S, V, Y) :- w(S, Y, W), word(S, I, W, _, _, _), I \= Y, ( up(S, I, V) ; climb(S, I, V, 3) ).
made_from(W, X) :- member(W-X, [elected-election, died-death, appointed-appointment, married-marriage, married-wedding, merged-merger, founded-foundation, closed-closure, arrived-arrival, departed-departure, built-construction, constructed-construction, destroyed-destruction, launched-launch, released-release, collapsed-collapse, signed-signing]), !.
made_from(W, X) :- atom_concat(Stem, ing, X), atom_length(Stem, L), L > 2, ( atom_concat(Stem, ed, W) ; atom_concat(Stem, e, E), atom_concat(E, d, W) ), !.
% Its date has to be stated as a fact: "the opening was in 2016", with no "not", "may" or "would" and not below an "if". In "the opening in 2016 was
% cancelled" the year belongs to a plan, so a date inside the noun's own words isn't used.
at_mention(What, S, N, K) :- word(S, N, _, _, nsubj, H), stated(S, H), w(S, H, W), ( What = when(_, _) -> memberchk(W, [was, took, happened, occurred]), phrase(S, P, K, _) ; memberchk(W, [was, lasted, took]), length(S, P, K, _) ), \+ w(S, P, of), up(S, P, H).
stated(S, H) :- \+ ( word(S, _, W, _, D, H), ( memberchk(D, [aux, neg, mark, auxpass]) ; memberchk(W, [not, never, if]) ) ), ( word(S, H, _, _, root, _) ; word(S, H, _, _, conj, H1), stated(S, H1) ; word(S, H, _, _, ccomp, H1), word(S, H1, _, _, root, _), w(S, C, ';'), C < H1 ), !.
% The same verb again: it may be the same event or another one, so it can only make things unclear. It is surely another one if its subject has a
% name that the first one's doesn't have: "the Hill School was started in 1858, and the Lake School was started in 1865".
perhaps(S, V, V2) :- w(S, V, W), word(S, V2, W, _, _, _), V2 \= V, verb(S, V2), ( who(S, V, A), who(S, V2, B) -> ( subtract(A, B, []) ; subtract(B, A, []) ), ! ; true ).
who(S, V, Ws) :- ( word(S, N, _, P, D, V), memberchk(D, [nsubj, nsubjpass]), P \= pron -> true ; word(S, V, _, _, relcl, N) ), findall(W, ( word(S, I, W, P1, _, _), memberchk(P1, [noun, propn, adj, num]), under(S, I, N, 4) ), Ws).
under(_, N, N, _) :- !.
under(S, I, N, K) :- K > 0, up(S, I, H), \+ verb(S, H), K1 is K-1, under(S, H, N, K1).

% ---- 4. The answer ---------------------------------------------------------------------------------------------------------------------------
% yes, no, some (at one of the times listed), differ (two dates of one occurrence, and no telling which is its own) or open
sign(when(F, T), several(Ks), X) :- !, held(Ks, F, T, Ys), ( Ys = [yes] -> X = yes ; Ys = [no] -> X = no ; memberchk(yes, Ys) -> X = some ; X = open ).
sign(when(F, T), either(Ks), X) :- !, held(Ks, F, T, Ys), ( Ys = [yes] -> X = yes ; Ys = [no] -> X = no ; X = open ).
sign(when(F, T), K, X) :- holds(K, F, T, X).
sign(lasted(Way, N), L, X) :- fits(Way, N, L, X).
held(Ks, F, T, Ys) :- findall(Y, ( member(K, Ks), holds(K, F, T, Y) ), Ys0), sort(Ys0, Ys).
signs(What, Ks, X) :- findall(Y, ( member(K, Ks), sign(What, K, Y) ), Ys), ( memberchk(no, Ys), ( memberchk(yes, Ys) ; memberchk(some, Ys) ) -> X = differ ; memberchk(yes, Ys) -> X = yes ; memberchk(some, Ys) -> X = some ; memberchk(no, Ys) -> X = no ; X = open ).

reply(S, V, Words, What, Reading, State, Why) :- once(reply0(S, V, Words, What, Reading, State, Why)).
reply0(S, V, Words, What, Reading, State, Why) :- occurs(S, V, What, Os), !,
    (   undated(S, V, Words, Os) -> State = unclear, Why = no_date_of_its_own
    ;   meant(S, Words, Os, M), ( M = all(Ms) -> true ; Ms = [] ), findall(Id-X, ( member(occ(Id, _, _, Ks), Ms), signs(What, Ks, X) ), Xs),
        (   Ms == [] -> State = unclear, Why = words_of_two_occurrences
        ;   other_mention(Reading, S, V, Words, What, Os, Xs, State0, Why0) -> State = State0, Why = Why0
        ;   verdict(Reading, Xs, State, Why) ) ).
% No date at the verb: a second mention may have it. The answer then rests on the two being the same event.
reply0(S, V, _, What, Reading, State, Why) :- same(S, V, N, _), findall(K, at_mention(What, S, N, K), Ks), Ks \== [], !, signs(What, Ks, X), verdict(Reading, [V-1-X], State, Why0), ( memberchk(State, [for, against]) -> Why = assumed(same_event(V, N)) ; Why = Why0 ).
reply0(_, _, _, _, _, silent, no_date).

same(S, V, N, declared) :- same_event(S, V, N).
same(S, V, N, likely) :- \+ same_event(S, V, _), likely_same(S, V, N).
% A conflict about this one occurrence says nothing against "ever": that question stays open, and the conflict is kept in the reason.
other_mention(Reading, S, V, _, What, [_], [Id-X], State, Why) :- memberchk(X, [yes, no]), same(S, V, N, How), findall(K, at_mention(What, S, N, K), Ks), signs(What, Ks, Y), opposite(X, Y), !,
    ( How = declared, Reading == ever -> State = unclear, Why = conflict_about(Id, assumed(same_event(V, N))) ; How = declared -> State = contradiction, Why = assumed(same_event(V, N)) ; State = unclear, Why = contradiction_if_same_event(Id, V, N) ).
other_mention(Reading, S, V, Words, What, _, Xs, unclear, same_or_another(V2)) :- Reading \== ever, perhaps(S, V, V2), findall(W, ( member(I, Words), I > V, content(S, I), w(S, I, W) ), Ws),
    once(( occurs(S, V2, What, Os2), member(O, Os2), O = occ(_, _, _, Ks), fits_words(S, O, Ws), signs(What, Ks, Y), member(_-X, Xs), opposite(X, Y) )), !.
opposite(yes, no). opposite(no, yes).

% any and ever: one sure yes is enough. this: several that fit have to agree, or it stays open which one is meant.
% A no needs a no from all of them, and isn't one for "ever": "did they ever play there in 2018?" isn't refuted by a concert in 2015.
verdict(any, Xs, for, Id) :- member(Id-X, Xs), memberchk(X, [yes, some]), !.
verdict(ever, Xs, for, Id) :- member(Id-X, Xs), memberchk(X, [yes, some]), !.
verdict(this, Xs, for, Ids) :- all_are(yes, Xs, Ids), !.
verdict(R, Xs, against, Ids) :- R \== ever, all_are(no, Xs, Ids), !.
verdict(_, Xs, unclear, dates_differ(Id)) :- member(Id-differ, Xs), !.
verdict(this, Xs, unclear, which_one(Ids)) :- member(_-X, Xs), memberchk(X, [yes, some]), !, findall(Id, member(Id-_, Xs), Ids).
verdict(ever, Xs, silent, not_the_only_time) :- all_are(no, Xs, _), !.
verdict(_, _, silent, too_rough).
% Of nothing at all nothing is said, so an empty list is neither all yes nor all no.
all_are(X, Xs, Ids) :- Xs = [_|_], forall(member(_-Y, Xs), Y == X), findall(Id, member(Id-_, Xs), Ids).

% ---- 5. What a mark does ---------------------------------------------------------------------------------------------------------------------
% mark_policy(Question, Mark, Effect) is declared by whoever asks, for one kind of question. None comes with this file. Marks are those of
% ../evidence_controls/beside/marks.pl: claimed, denied, supposed, aimed, reported, unclear.
%   use       as if it were claimed       hold    the answer is insufficient evidence      turn    a denial: speaks against its own time, and says nothing on others
% A mark that nobody has a policy for holds the answer, and says so.
marked_answer(_, claimed, State, Why, State, Why) :- !.
marked_answer(Q, Mark, State, Why, State1, Why1) :- ( mark_policy(Q, Mark, E) -> true ; E = undeclared ), effect(E, Mark, State, Why, State1, Why1), !.
effect(use, _, State, Why, State, Why).
effect(turn, Mark, for, Why, against, turned(Mark, Why)).
effect(turn, Mark, against, _, silent, turned(Mark)).
effect(_, _, State, Why, State, Why) :- memberchk(State, [silent, unclear]).
effect(hold, Mark, _, _, silent, held(Mark)).
effect(turn, Mark, _, _, unclear, held(Mark)).
effect(undeclared, Mark, _, _, silent, no_policy(Mark)).

replies :- current_prolog_flag(argv, [File|_]), consult(File), forall(asked(Q, S, V, Ws, What, Reading), ( reply(S, V, Ws, What, Reading, A, Why), format("~w\t~w\t~w~n", [Q, A, Why]) )).
