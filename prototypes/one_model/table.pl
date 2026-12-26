% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The table that the grammar gives the model for one sentence: who did what,
% and which words can be a subject or what a pronoun stands for. One sentence in, one line out.
%
%   swipl -q -g main -t halt table.pl < tokens.jsonl
%
% Tokens as in ../clause_rules/clauses.pl. Out: [Actions, Nouns], Nouns = [[Place, noun or pron, Strength], ...]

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
    nb_setval(rules, all), set_stream(user_input, encoding(utf8)), nb_setval(used, []),
    repeat, read_line_to_string(user_input, L),
    ( L == end_of_file -> ! ; answer(L), fail ).

answer(L) :-
    atom_json_dict(L, Ls, []), clauses:tokens(Ls, Ts),
    clauses:actions(Ts, As), findall([R, V, S, O, X], member(act(R, V, S, O, X), As), Acts),
    nouns(Ts, Ns),
    json_write(current_output, [Acts, Ns], [width(0)]), nl.
