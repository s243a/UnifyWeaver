:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
%   swipl readings.pl WORDS.jsonl READINGS.jsonl [PART PARTS]
%
% Reads each clause of WORDS.jsonl with the bounded grammar, sentences inside
% sentences included, and writes one line for each: the parser's own status, how
% many readings there are and, for each reading, every use of a gated rule with the
% places (from 0) of its verbs and of the words that fill its roles.
%
% A word has only the class that the tagger gave it. So every word goes in under a
% name of its own, and the grammar's word table has no say beyond "the", "to" and
% the like.

:- use_module(library(http/json)).
:- use_module('../../src/unifyweaver/grammar/bounded_grammar').
:- use_module('../../src/unifyweaver/grammar/grammar_gates').

:- initialization(main, main).

main([In, Out]) :- main([In, Out, '0', '1']).
main([In, Out, P0, N0]) :-
    atom_number(P0, P), atom_number(N0, N),
    setup_call_cleanup(
        ( open(In, read, I, [encoding(utf8)]), open(Out, write, O, [encoding(utf8)]) ),
        each(I, O, 0, P, N),
        ( close(I), close(O) )).

each(I, O, K, P, N) :-
    read_line_to_string(I, Line),
    (   Line == end_of_file -> true
    ;   (   K mod N =:= P
        ->  atom_json_dict(Line, Row, []),
            read_words(Row.words, Dict),
            json_write_dict(O, Dict.put(row, K), [width(0)]), nl(O)
        ;   true
        ),
        K1 is K+1,
        each(I, O, K1, P, N)
    ).

read_words(Words, _{status:Status, trees:Trees, readings:Readings}) :-
    findall(T-Rs, ( nth0(K, Words, W), word_rows(K, W, T, Rs) ), Pairs),
    pairs_keys_values(Pairs, Tokens, Rows),
    append(Rows, Extra),
    parse_sentence(tokens(Tokens), [nested(true), extra_words(Extra)], result(S, _, Counts, Parses)),
    format(string(Status), "~w", [S]),
    ( Counts = counts(Trees, _) -> true ; Trees = 0 ),
    findall(Uses, ( S == complete, member(parse(_, Tree, _), Parses), uses(Tree, Uses) ), Readings).

%  One token, and the lex/2 rows that go with it.
word_rows(K, W, token(K, Name, span(K, K1)), Rows) :-
    K1 is K+1,
    (   get_dict(function, W, F)
    ->  atom_string(Name, F), Rows = []
    ;   format(atom(Name), "~w#~d", [W.text, K]),
        atom_number(Place, K),
        findall(lex(Name, C), class(W.is, W, Place, C), Rows)
    ).

class("J", _, L, adjective(L)).
class("V", _, L, verb(L, past, Frame)) :- member(Frame, [transitive, motion]).
class("P", _, L, verb(L, participle, transitive)).
class("B", _, L, verb(L, base, transitive)).
class("N", W, L, noun(L, Number, Countness)) :-
    (   W.plural == true -> Number = plural, Countness = count
    ;   Number = singular, member(Countness, [count, mass])
    ).

% ---------------------------------------------------------------------------
% The uses of gated rules, with places in place of logical types. The rules and
% the order are tree_uses/3's, and uses/2 stops if the two ever differ.
% ---------------------------------------------------------------------------

uses(Tree, Uses) :-
    phrase(main(Tree), Uses),
    tree_uses(Tree, [], Same),
    findall(R, ( member(D, Uses), atom_string(R, D.rule) ), Rules),
    findall(R, member(use(R, _, _), Same), Rules0),
    ( Rules == Rules0 -> true ; throw(error(uses_differ(Tree), _)) ).

main(transitive(V, A, T)) --> use(transitive, [V], [agent-A, theme-T]), nps([A, T]).
main(passive(V, A, T)) --> use(passive, [V], [agent-A, theme-T]), nps([A, T]).
main(motion(V, A, D)) --> use(motion, [V], [agent-A, destination-D]), nps([A, D]).
main(motion_purpose(V, A, D, intended(W, _, G))) -->
    use(motion_purpose, [V, W], [agent-A, destination-D, goal-G]), nps([A, D, G]).

nps([]) --> [].
nps([N | Ns]) --> np(N), nps(Ns).

np(np(_, _, _)) --> [].
np(rel(X, C)) --> clause(C, X).

clause(transitive(V, gap, T), X) --> use(rel_transitive, [V], [agent-X, theme-T]), nps([T]).
clause(transitive_object(V, A, gap), X) --> use(rel_object, [V], [agent-A, theme-X]), nps([A]).
clause(passive(V, A, gap), X) --> use(rel_passive, [V], [agent-A, theme-X]), nps([A]).
clause(motion(V, gap, D), X) --> use(rel_motion, [V], [agent-X, destination-D]), nps([D]).
clause(motion_purpose(V, gap, D, intended(W, _, G)), X) -->
    use(rel_motion_purpose, [V, W], [agent-X, destination-D, goal-G]), nps([D, G]).

use(Rule, Verbs, Fills) -->
    { findall(I, member(verb(I, _, _), Verbs), Is),
      findall(Role-Places, ( member(Role-NP, Fills), places(NP, Places) ), Pairs),
      dict_pairs(Roles, _, Pairs) },
    [_{rule:Rule, verbs:Is, roles:Roles}].

%  The places of a noun phrase's own words; the last is its noun.
places(rel(NP, _), Places) :- places(NP, Places).
places(np(Det, Adjectives, noun(N, _, _)), Places) :-
    findall(I, ( Det = det(I, _, _) ; member(adj(I, _, _), Adjectives) ; I = N ), Places).
