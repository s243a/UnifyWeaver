% The same answer rules on facts from the bounded grammar instead of spaCy:
%   swipl -q -g demo -t halt grammar_demo.pl
:- use_module('../../src/unifyweaver/grammar/bounded_grammar').
:- use_module(rules).
:- dynamic word/5, link/4, type/3, action/3, hit/3, asks/2, wants/4, kind/2, g1/2.

% The search: "cats that chased a dog".
kind(q, [cat]).
wants(q, chase, side, [theme]).   wants(q, chase, thing, []).   wants(q, chase, other, [agent]).

ask(Text, Answer, Why) :-
    maplist(retractall, [word(_, _, _, _, _), action(_, _, _), hit(_, _, _), asks(_, _), g1(_, _)]),
    parse_sentence(Text, result(Status, _, _, Parses)),
    (   Status == complete, Parses = [parse(H, _, Facts)]
    ->  forall(member(F, Facts), assertz(g1(s, F))),
        forall(g1(s, entity(H, X, W)), assertz(word(s, X, W, W, 'NOUN'))),
        forall(g1(s, event(H, E, chase, _)), assertz(action(s, E, chase))),
        forall(g1(s, entity(H, X, dog)), assertz(hit(s, side, X))),
        assertz(asks(s, q)),
        answer(s, Answer, Why)
    ;   Answer = not_read, Why = Status
    ).

demo :-
    forall(member(T, ["The cat chased the dog.", "The dog was chased by the cat.", "The dog chased the cat.",
                      "The giant chased the dog.", "The cat went to the store.", "The dog was chased."]),
           ( ask(T, A, W), format("~w~t~40|~w  ~w~n", [T, A, W]) )).
