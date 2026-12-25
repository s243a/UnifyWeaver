% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The classifier's slot labels for one predicate (trace.py): reads
% `Name/Arity.` then the program's terms on standard input, and prints
% `[N1, ...] [C1, ...]`: the slots(N) of each findall(Kind, slots(N), _)
% label (a list output, or a list the clause keeps) and of each
% aggregate(count, slots(C), _) label.
:- initialization(main, main).
:- use_module('../../src/unifyweaver/targets/ptx_body_shape').

main :-
    read_term(user_input, PI, []),
    read_all(Ts),
    ptx_body_shape(PI, Ts, R),
    labels(R, findall(_, slots(N), _), N, Ns1),
    labels(R, aggregate(count, slots(C), _), C, Ns2),
    format("~w ~w~n", [Ns1, Ns2]).

labels(R, Pattern, V, Vs) :-
    findall(V, ( member(clause(_, shapes(_), L), R.clauses),
                 sub_term(T, L), nonvar(T), subsumes_term(Pattern, T), T = Pattern ), Vs).

read_all(Ts) :-
    read_term(user_input, T, []),
    (   T == end_of_file -> Ts = [] ; Ts = [T|R], read_all(R) ).
