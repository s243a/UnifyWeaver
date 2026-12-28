:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Tests for sentences inside sentences, parse_sentence/3 with nested(true).
%
% The parser is held against hand-written answers and against a second parser
% in this file. That one shares the word table and the lists of patterns and
% refused constructions with the tests of the flat grammar, but no code with
% the rules: it picks the noun and the end of every noun phrase, and then asks
% whether the words between them can be a clause.
%
% Usage (from repo root):
%   swipl -q -g "run_tests([nested_answers,nested_brute_force,cut_counts])" -t halt tests/test_nested_grammar.pl

:- ensure_loaded(test_bounded_grammar).
:- use_module('../src/unifyweaver/grammar/grammar_chart', [with_grammar/2, grammar_chart_lower/2]).

% ---------------------------------------------------------------------------
% Hand-written answers. answer(Sentence, Status, Derivations, Readings), each
% reading with
%   e(Mode, Verb@At, Roles)   an event and who fills its roles
%   of(Noun@At, Verb@At)      the event that says which one is meant
%   goal(Verb@At, Verb@At)    what the first was done for
% where At counts words from 0.
% ---------------------------------------------------------------------------

:- op(200, xfx, @).

% A clause at the end, in the middle, and one whose noun fills the other role.
answer("The cat that chased the dog went to the store.", complete, 1, [
    [ e(asserted, go@6, [agent-cat@1, destination-store@9]),
      e(described, chase@3, [agent-cat@1, theme-dog@5]), of(cat@1, chase@3) ]]).
answer("The cat that the dog chased went to the store.", complete, 1, [
    [ e(asserted, go@6, [agent-cat@1, destination-store@9]),
      e(described, chase@5, [agent-dog@4, theme-cat@1]), of(cat@1, chase@5) ]]).
answer("The dog saw the cat that was chased by the giant.", complete, 1, [
    [ e(asserted, see@2, [agent-dog@1, theme-cat@4]),
      e(described, chase@7, [agent-giant@10, theme-cat@4]), of(cat@4, chase@7) ]]).
answer("The cool cat that saw some old milk ran to the big store.", complete, 1, [
    [ e(asserted, run@8, [agent-cat@2, destination-store@12]),
      e(described, see@4, [agent-cat@2, theme-milk@7]), of(cat@2, see@4) ]]).

% The verb of a passive clause agrees with the noun that the clause is about.
answer("The cats that were chased by the dog saw the giant.", complete, 1, [
    [ e(asserted, see@8, [agent-cat@1, theme-giant@10]),
      e(described, chase@4, [agent-dog@7, theme-cat@1]), of(cat@1, chase@4) ]]).
answer("The cats that was chased by the dog saw the giant.", no_parse, 0, []).
answer("The cat that chased the dogs was seen by the giant.", complete, 1, [
    [ e(asserted, see@7, [agent-giant@10, theme-cat@1]),
      e(described, chase@3, [agent-cat@1, theme-dog@5]), of(cat@1, chase@3) ]]).
answer("The cat that chased the dogs were seen by the giant.", no_parse, 0, []).

% Two deep: each opens at the end of the last, or in the middle of it.
answer("The cat chased the dog that saw the sheep that went to the store.", complete, 2, [
    [ e(asserted, chase@2, [agent-cat@1, theme-dog@4]),
      e(described, see@6, [agent-dog@4, theme-sheep@8]), of(dog@4, see@6),
      e(described, go@10, [agent-sheep@8, destination-store@13]), of(sheep@8, go@10) ]]).
answer("The cat that the dog that the giant saw chased went to the store.", complete, 1, [
    [ e(asserted, go@10, [agent-cat@1, destination-store@13]),
      e(described, see@8, [agent-giant@7, theme-dog@4]), of(dog@4, see@8),
      e(described, chase@9, [agent-dog@4, theme-cat@1]), of(cat@1, chase@9) ]]).
answer("The cat that went to the store that the dog saw was chased by the giant.", complete, 1, [
    [ e(asserted, chase@12, [agent-giant@15, theme-cat@1]),
      e(described, go@3, [agent-cat@1, destination-store@6]), of(cat@1, go@3),
      e(described, see@10, [agent-dog@9, theme-store@6]), of(store@6, see@10) ]]).

% Two clauses side by side.
answer("The cat that chased the dog saw the giant that cut the wood.", complete, 1, [
    [ e(asserted, see@6, [agent-cat@1, theme-giant@8]),
      e(described, chase@3, [agent-cat@1, theme-dog@5]), of(cat@1, chase@3),
      e(described, cut@10, [agent-giant@8, theme-wood@12]), of(giant@8, cut@10) ]]).

% Who is going to buy the milk: the cat, or the dog?
answer("The dog went to the cat that went to the store to buy milk.", complete, 2, [
    [ e(asserted, go@2, [agent-dog@1, destination-cat@5]),
      e(described, go@7, [agent-cat@5, destination-store@10]), of(cat@5, go@7),
      e(intended, buy@12, [agent-cat@5, theme-milk@13]), goal(go@7, buy@12) ],
    [ e(asserted, go@2, [agent-dog@1, destination-cat@5]),
      e(described, go@7, [agent-cat@5, destination-store@10]), of(cat@5, go@7),
      e(intended, buy@12, [agent-dog@1, theme-milk@13]), goal(go@2, buy@12) ]]).
% Here only the cat can.
answer("The cat that the dog chased went to the store to buy milk.", complete, 1, [
    [ e(asserted, go@6, [agent-cat@1, destination-store@9]),
      e(described, chase@5, [agent-dog@4, theme-cat@1]), of(cat@1, chase@5),
      e(intended, buy@11, [agent-cat@1, theme-milk@12]), goal(go@6, buy@11) ]]).

% "cut wood" is seen, and the giant cut the light.
answer("The giant that saw cut wood cut the light.", complete, 1, [
    [ e(asserted, cut@6, [agent-giant@1, theme-light@8]),
      e(described, see@3, [agent-giant@1, theme-wood@5]), of(giant@1, see@3) ]]).

% Without a clause nothing changes.
answer("The cat chased the dog.", complete, 1, [
    [ e(asserted, chase@2, [agent-cat@1, theme-dog@4]) ]]).

% A deep phrase that is no sentence, a clause that the rules leave out, and
% constructions that are still refused.
answer("The cat that chased the dog that saw the giant.", no_parse, 0, []).
answer("The store that the cat went to was seen by the dog.", no_parse, 0, []).
answer("The cat and the dog that saw the giant went to the store.", unsupported(coordination), 0, []).
answer("The cat that chased the dog went to the store to the giant.", unsupported(second_destination), 0, []).
answer("The cat that saw the dog that saw the cat that saw the dog went to the store.",
       incomplete(length), none, []).

facts_reading(Facts, Reading) :-
    findall(X-(L@At), ( member(entity(_, X, L), Facts), member(np(_, X, _, head(At), _), Facts) ), Nouns),
    findall(E-(L@At), ( member(event(_, E, L, _), Facts), member(unit(_, _, E, span(At, _), _, _), Facts) ), Verbs),
    findall(Item,
            (   member(event(_, E, _, Mode), Facts), memberchk(E-V, Verbs),
                findall(R-N, ( member(role(_, E, R, X), Facts), memberchk(X-N, Nouns) ), Roles),
                Item = e(Mode, V, Roles)
            ;   member(clause(_, X, E), Facts), memberchk(X-N, Nouns), memberchk(E-V, Verbs), Item = of(N, V)
            ;   member(purpose(_, E, G), Facts), memberchk(E-V, Verbs), memberchk(G-W, Verbs), Item = goal(V, W)
            ),
            Items),
    msort(Items, Reading).

% ---------------------------------------------------------------------------
% The second parser. span_np(+Words, +I, +J, -Number, -Tree) covers exactly the
% words I up to J, where Words is a term w(Word0, Word1, ...).
% ---------------------------------------------------------------------------

word_at(Words, I, W) :- K is I + 1, arg(K, Words, W).
verb_at(Words, I, Form, Frame, verb(I, W, L)) :- word_at(Words, I, W), lex(W, verb(L, Form, Frame)).

span_np(Words, I, J, Number, Tree) :-
    between(I, J, Head), Head < J, Head - I =< 3,
    word_at(Words, Head, Noun), lex(Noun, noun(L, Number, Count)),
    (   word_at(Words, I, D), I < Head, lex(D, determiner(T))
    ,   Det = det(I, D, T), From is I + 1, fits(D, Number-Count)
    ;   Det = none, From = I, fits(none, Number-Count)
    ),
    Many is Head - From, Many =< 2,
    adjectives_at(From, Head, Words, As),
    Core = np(Det, As, noun(Head, Noun, L)),
    End is Head + 1,
    (   End =:= J -> Tree = Core
    ;   word_at(Words, End, that), Start is End + 1,
        span_clause(Words, Start, J, Number, Clause), Tree = rel(Core, Clause)
    ).

adjectives_at(I, I, _, []) :- !.
adjectives_at(I, J, Words, [adj(I, W, L) | As]) :-
    word_at(Words, I, W), lex(W, adjective(L)), K is I + 1, adjectives_at(K, J, Words, As).

span_clause(Words, I, J, Number, Clause) :-
    Next is I + 1, Last is J - 1, I < Last,
    (   verb_at(Words, I, past, transitive, V), span_np(Words, Next, J, _, P), Clause = transitive(V, gap, P)
    ;   verb_at(Words, Last, past, transitive, V), span_np(Words, I, Last, _, A),
        Clause = transitive_object(V, A, gap)
    ;   word_at(Words, I, Be), memberchk(Be-Number, [was-singular, were-plural]),
        verb_at(Words, Next, participle, transitive, V), By is I + 2, By < J, word_at(Words, By, by),
        From is I + 3, span_np(Words, From, J, _, A), Clause = passive(V, A, gap)
    ;   verb_at(Words, I, past, motion, V), word_at(Words, Next, to), From is I + 2,
        (   span_np(Words, From, J, _, D), Clause = motion(V, gap, D)
        ;   between(From, Last, To), word_at(Words, To, to), To + 1 < J, From < To,
            At is To + 1, verb_at(Words, At, base, transitive, V2), Goal is To + 2,
            span_np(Words, From, To, _, D), span_np(Words, Goal, J, _, P),
            Clause = motion_purpose(V, gap, D, intended(V2, gap, P))
        )
    ).

% cover(+Slots, +Words, +I, +J, -Found): lay a pattern or a refused construction
% of the flat tests over the words I up to J, with such noun phrases.
cover([], _, J, J, []).
cover([Slot | Slots], Words, I, J, Found) :-
    I < J,
    (   Slot = np(R) -> between(I, J, K), I < K, span_np(Words, I, K, N, T), Found = [R-N-T | Rest]
    ;   Slot = long_np(_) -> between(I, J, K), K - I >= 4, long_phrase(Words, I, K), Found = Rest
    ;   Slot == rest -> K = J, Found = Rest
    ;   K is I + 1, word_at(Words, I, W), fill_slot(Slot, W, I, Item), Found = [Item | Rest]
    ),
    cover(Slots, Words, K, J, Rest).

long_phrase(Words, I, J) :-
    findall(W, ( K0 is J - 1, between(I, K0, K), word_at(Words, K, W) ), Ws),
    length(Ws, N), Least is N - 2, Most is N - 1, between(Least, Most, Count), Count >= 3,
    np_slots(x, Count, Slots), length(Slots, N),
    lay(Slots, Ws, 0, Items), agreeing(Items), !.

agree(Found) :- forall(member(be(R, N), Found), ( memberchk(R-N1-_, Found), N1 == N )).

nested_brute_force(List, Trees, Status) :-
    Words =.. [w | List],
    length(List, J),
    findall(Tree,
            ( pattern(Pattern, Slots), named_in(Slots, List), cover(Slots, Words, 0, J, Found), agree(Found),
              memberchk(v-V, Found), found_tree(Pattern, V, Found, Tree) ),
            Unsorted),
    msort(Unsorted, Trees),
    (   refused(Name, Slots), Name \== relative_clause, named_in(Slots, List),
        cover(Slots, Words, 0, J, Found), agree(Found)
    ->  Status = unsupported(Name)
    ;   Trees == [] -> Status = no_parse
    ;   Status = complete
    ).

named_in(Slots, Words) :- forall(member(word(W), Slots), memberchk(W, Words)).

found_tree(motion, V, Found, motion(V, A, D)) :- !, memberchk(a-_-A, Found), memberchk(d-_-D, Found).
found_tree(motion_purpose, V, Found, motion_purpose(V, A, D, intended(V2, A, G))) :- !,
    memberchk(a-_-A, Found), memberchk(d-_-D, Found), memberchk(v2-V2, Found), memberchk(g-_-G, Found).
found_tree(Pattern, V, Found, Tree) :-
    memberchk(a-_-A, Found), memberchk(p-_-P, Found), Tree =.. [Pattern, V, A, P].

% ---------------------------------------------------------------------------
% Sentences to run it on
% ---------------------------------------------------------------------------

% All of 1 to 6 words, the shortest that hold a clause.
short_nested_sentences(Sentences) :-
    findall(Words,
            ( between(1, 6, N), length(Words, N), maplist(one_from([cats, that, saw, cut, sheep]), Words) ),
            Sentences).

% Patterns and refused constructions whose noun phrases have clauses, up to 16
% words, which is room for 4 clauses inside each other. A third of them have one word replaced, dropped or repeated.
random_nested_sentences(Count, Sentences) :-
    set_random(seed(17)),
    findall(S, pattern(_, S), Accepted),
    findall(S, ( refused(N, S), \+ memberchk(N, [relative_clause, too_many_adjectives]) ), Refused),
    length(Sentences, Count),
    maplist(random_nested(Accepted, Refused), Sentences).

random_nested(Accepted, Refused, Words) :-
    repeat,
    ( maybe(0.75) -> random_member(Slots, Accepted) ; random_member(Slots, Refused) ),
    (   maybe(0.6) -> phrase(any_phrases(Slots, 0.5), Words0)
    ;   random_between(2, 4, Depth), phrase(short_phrases(Slots, Depth), Words0)
    ),
    length(Words0, Length0), Length0 =< 16,
    memberchk(that, Words0),
    ( maybe(0.33) -> disturb(Words0, Words) ; Words = Words0 ),
    length(Words, Length),
    Length =< 16,
    !.

% Phrases of any length. Each has a clause with probability P.
any_phrases([], _) --> [].
any_phrases([Slot | Slots], P) -->
    { random_words(Slot, Words) }, Words,
    (   { Slot = np(_), maybe(P) }
    ->  { random_clause(Words, Clause), Less is P * 0.7 }, [that], any_phrases(Clause, Less)
    ;   []
    ),
    any_phrases(Slots, P).

% Short phrases, one of them with a clause that holds Depth clauses in all,
% one inside the other.
short_phrases(Slots, Depth) -->
    { findall(N, nth1(N, Slots, np(_)), Ns), random_member(Host, Ns) },
    short_phrases(Slots, 1, Host, Depth).

short_phrases([], _, _, _) --> [].
short_phrases([Slot | Slots], N, Host, Depth) -->
    (   { Slot = np(_) }
    ->  { random_member(Words, [[cats], [dogs], [milk], [the, sheep]]) }, Words,
        (   { N =:= Host, Depth > 0 }
        ->  { random_clause(Words, Clause), Less is Depth - 1 }, [that], short_phrases(Clause, Less)
        ;   []
        )
    ;   { random_words(Slot, Words) }, Words
    ),
    { N1 is N + 1 },
    short_phrases(Slots, N1, Host, Depth).

random_clause(Words, Clause) :-
    last(Words, Noun),
    ( lex(Noun, noun(_, plural, _)) -> Be = were ; Be = was ),
    random_member(Clause, [[verb(past, transitive, v), np(p)], [np(a), verb(past, transitive, v)],
                           [verb(past, motion, v), word(to), np(d)],
                           [verb(past, motion, v), word(to), np(d), word(to), verb(base, transitive, w), np(g)],
                           [word(Be), verb(participle, transitive, v), word(by), np(a)]]).

check_nested(Words, Status-Depth) :-
    atomic_list_concat(Words, ' ', Text),
    ( append(Start, ['.'], Words) -> Read = Start ; Read = Words ),
    nested_brute_force(Read, Trees, Status),
    length(Trees, Derivations),
    sort(Trees, Distinct),
    length(Distinct, Found),
    parse_sentence(Text, [nested(true), max_parses(1000)], Result),
    (   Result = result(Status, none, counts(Found, Derivations), Parses),
        findall(T, member(parse(_, T, _), Parses), Got),
        length(Got, Found),
        sort(Got, Distinct)
    ->  true
    ;   format(user_error, "~w: want ~q ~q~n got ~q~n", [Text, Status, Trees, Result]),
        fail
    ),
    depth(Distinct, Depth).

% How many clauses lie inside each other, at most.
depth(Term, Depth) :-
    (   compound(Term)
    ->  Term =.. [F | Args], maplist(depth, Args, Ds), max_list([0 | Ds], D),
        ( F == rel -> Depth is D + 1 ; Depth = D )
    ;   Depth = 0
    ).

% ---------------------------------------------------------------------------

:- begin_tests(nested_answers).

test(answer, [forall(answer(Text, Status, Derivations, Readings)), nondet]) :-
    parse_sentence(Text, [nested(true)], result(Got, _, Counts, Parses)),
    assertion(Got == Status),
    (   Derivations == none -> assertion(Counts == none)
    ;   length(Readings, Found), assertion(Counts == counts(Found, Derivations))
    ),
    findall(R, ( member(parse(_, _, Facts), Parses), facts_reading(Facts, R) ), GotReadings),
    maplist(msort, Readings, Want),
    assertion(GotReadings == Want).

test(without_the_word_that_nothing_changes, [forall(fixture(_, _, Input, Options0, _)), nondet]) :-
    fixture_options(Options0, Options),
    parse_sentence(Input, Options, Flat),
    parse_sentence(Input, [nested(true) | Options], Nested),
    (   string(Input), sub_string(Input, _, _, _, " that ") -> true
    ;   assertion(Nested == Flat)
    ).

test(off_by_default) :-
    Text = "The cat that chased the dog went to the store.",
    parse_sentence(Text, R0), parse_sentence(Text, [nested(false)], R1),
    assertion(R0 == R1),
    assertion(R0 = result(unsupported(relative_clause), _, _, _)).

test(with_other_rules_left_out) :-
    parse_sentence("The cat that was chased by the dog saw the giant.", [nested(true), without([passive])],
                   result(Status, _, _, _)),
    assertion(Status == complete),          % the sentence pattern is gone, the clause is not
    parse_sentence("The dog that saw the giant was chased by the cat.", [nested(true), without([passive])],
                   result(Status2, _, _, _)),
    assertion(Status2 == no_parse).

test(wrong_option, [throws(error(type_error(_, 3), _))]) :-
    parse_sentence("The cat chased the dog.", [nested(3)], _).

% Only a noun can stand for several rows of the word table in one tree.
test(derivations_multiply_by_noun) :-
    parse_sentence("The sheep that saw the sheep that the sheep saw chased the sheep.", [nested(true)],
                   result(complete, _, Counts, _)),
    assertion(Counts == counts(1, 16)).

:- end_tests(nested_answers).

:- begin_tests(nested_brute_force).

test(all_short_sentences) :-
    short_nested_sentences(Sentences),
    length(Sentences, Count), assertion(Count == 19530),
    concurrent_maplist(check_nested, Sentences, All),
    msort(All, Sorted), clumped(Sorted, Kinds),
    assertion(( memberchk((complete-1)-N, Kinds), N > 20 )).

test(random_sentences) :-
    random_nested_sentences(3000, Sentences),
    concurrent_maplist(check_nested, Sentences, All),
    msort(All, Sorted), clumped(Sorted, Kinds),
    forall(member(Depth-Least, [1-700, 2-200, 3-50, 4-1]),
           ( findall(N, member((complete-Depth)-N, Kinds), Ns), sum_list(Ns, Sum),
             assertion(( Depth > 0, Sum >= Least )) )).

:- end_tests(nested_brute_force).

% ---------------------------------------------------------------------------
% Counts that could pass 2^24 are cut at 2^20. No sentence comes near, so this
% builds the operations for made-up counts and works them out.
% ---------------------------------------------------------------------------

% built(+Goal, +Inputs, +Given, ?V, -Value): Goal makes V out of the wires
% Inputs, and Value is what V holds when each input has its Given number.
built(Goal, Inputs, Given, V, Value) :-
    operations(Goal, Inputs, V, Lines),
    pairs_keys_values(Start, Inputs, Given),
    foldl(work_out, Lines, Start, End),
    ( V = V1-V2 -> value_of(End, V1, X1), value_of(End, V2, X2), Value = X1-X2 ; value_of(End, V, Value) ).

:- dynamic made/2, made_table/2.

% The operations don't depend on the numbers given, so they are made once.
operations(Goal, Inputs, V, Lines) :-
    copy_term(Goal-V, Key), numbervars(Key, 0, _), term_to_atom(Key, Name),
    ( made(Name, _) -> true ; make_operations(Name, Goal, Inputs, V) ),
    made(Name, V-Lines).

make_operations(Name, Goal, Inputs, V) :-
    with_grammar([nested(true)],
        ( forall(member(W, Inputs), assertz(grammar_chart:wire_range(W, 0, 16000000))),
          ( memberchk(Goal, [ranks(_, _), split(_), cut_times(_, _, _)]) -> call(Goal) ; call(grammar_chart:Goal) ),
          findall(N-(W-Op), grammar_chart:op_line(N, W, Op), Lines0), keysort(Lines0, Lines),
          forall(( grammar_chart:data_table(T, _, Values, _), \+ made_table(T, _) ),
                 ( Row =.. [row | Values], assertz(made_table(T, Row)) )),
          assertz(made(Name, V-Lines)) )).

ranks_of([], _, [], []).
ranks_of([N | Ns], K, [Bit | Bits], [R | Rs]) :-
    (   integer(K), K < N -> Bit = 1, R = K, Rest = taken
    ;   Bit = 0, R = 0, ( integer(K) -> Rest is K - N ; Rest = K )
    ),
    ranks_of(Ns, Rest, Bits, Rs).

cut_times(A, B, V) :-
    retract(grammar_chart:wire_range(B, _, _)), assertz(grammar_chart:wire_range(B, 0, 15)),
    grammar_chart:at_most_enough(A, Cut), grammar_chart:times(Cut, B, V).

work_out(_-(W-Op), Known, [W-V | Known]) :- op_value(Op, Known, V).

op_value(times(A, B), Known, V) :- value_of(Known, A, X), value_of(Known, B, Y), V is X * Y.
op_value(linear(Bias, Terms), Known, V) :-
    foldl([X-K, S0, S]>>( value_of(Known, X, Y), S is S0 + K * Y ), Terms, Bias, V).
op_value(bit(E), Known, V) :- truth(E, Known, V).
op_value(read(Table, Index), Known, V) :-
    value_of(Known, Index, I), made_table(Table, Row), I1 is I + 1, arg(I1, Row, V).

truth(and(A, B), Known, V) :- !, truth(A, Known, X), truth(B, Known, Y), V is X * Y.
truth(lt(A, B), Known, V) :- !, value_of(Known, A, X), value_of(Known, B, Y), ( X < Y -> V = 1 ; V = 0 ).
truth(ge(A, B), Known, V) :- !, value_of(Known, A, X), value_of(Known, B, Y), ( X >= Y -> V = 1 ; V = 0 ).
truth(W, Known, V) :- value_of(Known, W, V).

value_of(Known, Ws, Vs) :- is_list(Ws), !, maplist(value_of(Known), Ws, Vs).
value_of(Known, W, V) :- ( number(W) -> V = W ; memberchk(W-V, Known) ).

% ranks(-Bits, -Ranks): the choice among three alternatives with a, b and c
% parses, for parse k of the phrase, and k's number among those of the chosen.
ranks(Bits, Ranks) :-
    retract(grammar_chart:wire_range(k, _, _)), assertz(grammar_chart:wire_range(k, 0, 63)),
    findall(go(W, W, none, at(W, 0, 1, 0)), member(W, [a, b, c]), Gos),
    grammar_chart:follow_each(Gos, a, 0, 1, k, 0, Chosen),
    findall(Bit, ( member(W, [a, b, c]), memberchk(W-Bit, Chosen) ), Bits),
    findall(R, ( member(W, [a, b, c]), grammar_chart:path(W, 0, 1, _, R, _) ), Ranks).

% split(-Sides): parse k of a phrase whose two parts have a and b parses.
split([R1, R2]) :-
    retract(grammar_chart:wire_range(k, _, _)), assertz(grammar_chart:wire_range(k, 0, 63)),
    retract(grammar_chart:wire_range(b, _, _)), assertz(grammar_chart:wire_range(b, 0, 262144)),
    grammar_chart:split_rank(k, a, b, R1, R2).

made_up_count(N) :- grammar_chart:enough(E), member(D, [-1, 0, 1]), N is E + D.
made_up_count(N) :- member(N, [0, 1, 63, 64, 524288, 16000000]).

:- begin_tests(cut_counts).

test(sum, [forall(( made_up_count(A), made_up_count(B) )), nondet]) :-
    grammar_chart:enough(E),
    built(total([a, b], V), [a, b], [A, B], V, Got),
    True is A + B,
    ( True < E -> assertion(Got == True) ; assertion(Got >= E) ),
    assertion(Got =< True),
    assertion(Got < 16777216).

% The K-th parse: whether K is among the first A + B, for each K that can be asked.
test(rank, [forall(( made_up_count(A), made_up_count(B) )), nondet]) :-
    built(count_so_far(a, b, V), [a, b], [A, B], V, Got),
    forall(between(0, 63, K), ( K < Got -> assertion(K < A + B) ; assertion(K >= A + B) )).

% The same through the code that follows parse K: which of three alternatives it
% takes, and with which rank. K is asked only if there are that many parses.
test(alternative, [forall(( made_up_count(A), made_up_count(B), member(C, [0, 1, 1048576]) )), nondet]) :-
    forall(( member(K, [0, 1, 2, 62, 63]), K < A + B + C ),
           ( ranks_of([A, B, C], K, Bits, Ranks),
             built(ranks(BitWs, RankWs), [k, a, b, c], [K, A, B, C], BitWs-RankWs, Got),
             assertion(Got == Bits-Ranks) )).

test(split, [forall(( made_up_count(A), member(B, [1, 2, 62, 63, 64, 65, 262144]) )), nondet]) :-
    forall(( member(K, [0, 1, 2, 62, 63]), K < A * B ),
           ( R1 is K // B, R2 is K mod B,
             built(split(Ws), [k, a, b], [K, A, B], Ws, Got),
             assertion(Got == [R1, R2]) )).

% A cut count times nothing is nothing, and times something still a lower bound.
test(product_of_a_cut_count, [forall(( made_up_count(A), member(B, [0, 1, 2, 15]) )), nondet]) :-
    built(cut_times(a, b, V), [a, b], [A, B], V, Got),
    grammar_chart:enough(E), True is A * B, Least is min(A, E) * B,
    assertion(Got == Least), assertion(Got =< True).

test(limits, [forall(member(O, [max_parses(4097), max_rank(1025)])),
              throws(error(domain_error(chart_grammar, more_than_nested_phrases_allow(_, _)), _))]) :-
    grammar_chart_lower([nested(true), parse(false), O], _).

test(product_is_refused, [throws(error(domain_error(chart_grammar, count_above(_)), _))]) :-
    built(times(a, b, V), [a, b], [1, 1], V, _).

test(flat_grammar_is_refused, [throws(error(domain_error(chart_grammar, count_above(_)), _))]) :-
    with_grammar([], ( forall(member(W, [a, b]), assertz(grammar_chart:wire_range(W, 0, 16000000))),
                       grammar_chart:total([a, b], _) )).

:- end_tests(cut_counts).
