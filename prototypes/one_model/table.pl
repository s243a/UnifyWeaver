% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The table that the grammar gives the model for one sentence: who did what,
% and which words can be a subject or what a pronoun stands for. One sentence in, one line out.
%
%   swipl -q -g main -t halt table.pl < tokens.jsonl
%   swipl -q -g main -t halt table.pl -- readings < tokens.jsonl      (for training)
%
% Tokens as in ../clause_rules/clauses.pl. Out: [Actions, Nouns], Nouns = [[Place, noun or pron, Strength], ...]
% With `readings`: every reading before one is chosen, as [Rule, Verb, Subject, Object, Strength, Used], where
% Used = [[Place, Use, Share], ...] is what the reading rests on. Its strength is the smallest of those shares.
% Place 0 is no word: it holds the weakest share of a clause that the reading skips, as a fixed cap.

:- use_module('../clause_rules/clauses', [actions/2]).
:- use_module(library(http/json)).
:- use_module(library(readutil)).

%% nouns(+Tokens, -Nouns)
%  A noun phrase ends in its head. The strength is that of the best reading,
%  less the chance that the next word belongs to the phrase too.
nouns(Ts, Ns) :-
    findall([H, K, S], ( append(_, [T|Rest], Ts), head_word(T, H, K, S0), goes_on(Rest, P), S is S0 * (1 - P), S >= 0.3 ), Ns).

head_word(tok(H, _, U), H, pron, 1.0) :- memberchk(pron-_, U), !.
head_word(T, H, noun, S) :-
    findall(C-I, ( b_setval(used, []), phrase(clauses:head(I, _), [T], []), b_getval(used, [_-_-C|_]) ), Rs),
    Rs = [_-H|_], findall(C, member(C-_, Rs), Cs), sum_list(Cs, S), \+ also_a_determiner(T).

also_a_determiner(tok(_, _, U)) :- memberchk(det-_, U).

goes_on([tok(_, _, U)|_], P) :- \+ memberchk(pron-_, U), \+ memberchk(det-_, U), !,
    findall(S, ( member(C-S, U), memberchk(C, [noun, name]) ), Ss), sum_list([0|Ss], P).
goes_on(_, 0).

main :-
    current_prolog_flag(argv, Argv),
    nb_setval(rules, all), set_stream(user_input, encoding(utf8)), nb_setval(used, []),
    repeat, read_line_to_string(user_input, L),
    ( L == end_of_file -> ! ; memberchk(readings, Argv) -> all_readings(L), fail ; answer(L), fail ).

answer(L) :-
    atom_json_dict(L, Ls, []), clauses:tokens(Ls, Ts),
    clauses:actions(Ts, As), findall([R, V, S, O, X], member(act(R, V, S, O, X), As), Acts),
    nouns(Ts, Ns),
    json_write(current_output, [Acts, Ns], [width(0)]), nl.

all_readings(L) :-
    atom_json_dict(L, Ls, []), clauses:tokens(Ls, Ts),
    clauses:readings(Ts, Rs), clauses:join_readings(Ts, Rs, Js), append(Rs, Js, All),
    findall([R, V, S, O, X, Us], ( member(r(X, _, act(R, V, S, O), Used), All), X >= 0.001,
                                   findall([I, C, P], ( member(I-C0-P, Used), term_to_atom(C0, C) ), Us) ), Out),
    json_write(current_output, Out, [width(0)]), nl.
