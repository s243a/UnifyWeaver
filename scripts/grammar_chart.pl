:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% grammar_chart.pl - command line for the grammar's GPU kernel
% (src/unifyweaver/grammar/grammar_chart.pl). Python's
% wam_circuit_py/grammar_chart.py calls it.
%
%   swipl scripts/grammar_chart.pl lower   < in.json > export.json
%   swipl scripts/grammar_chart.pl encode  < in.json > rows.json
%   swipl scripts/grammar_chart.pl compare < in.json > verdicts.json
%   swipl scripts/grammar_chart.pl show    < in.json > text.json
%   swipl scripts/grammar_chart.pl facts   < in.json > facts.json
%   swipl scripts/grammar_chart.pl facts_tables < in.json > tables.json
%
% in.json: {"options": "[max_parses(2)]",        a Prolog list, as text
%           "inputs": ["\"The cat ran.\"", ...],  Prolog terms, as text
%           "rows": [[[outputs for K = 0], [K = 1], ...], ...],
%           "rules": "sentence(...) --> ... ."}   optional: a whole grammar in
%                                       place of bounded_grammar_rules.pl
%           "read_with": "full"}        optional: the grammar that the rows come
%                                       from, "full" or the sha256 of a kernel's
%                                       own; another one here is refused
%
% encode writes [length, word, word, ...] per input, or null for input that
% the host refuses. compare decodes rows to whole parse_sentence/3 results and
% holds each against SWI's own: {"same": N, "wrong": [text, ...], ...}, with
% the CPU time that the decoding and SWI's parses took. show writes the decoded results as text. facts
% writes, for each input and each K, the facts of that parse as lists of plain
% values, and facts_tables the tables of grammar_facts.pl. gate_tables and
% gate_readings write what grammar_gates.pl has for a weighted chart. rules (no
% input needed) writes the rules in force, one text each, for a caller that
% wants to change one, and what each clause of sentence//1 and unsupported//1 is called.

:- use_module(library(http/json)).
:- use_module(library(main)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module('../src/unifyweaver/grammar/grammar_chart').
:- use_module('../src/unifyweaver/grammar/grammar_facts').
:- use_module('../src/unifyweaver/grammar/grammar_gates').
:- use_module('../src/unifyweaver/grammar/bounded_grammar').
:- use_module('../src/unifyweaver/grammar/bounded_grammar_rules', [rules_in_force/2, grammar_identity/2]).

:- initialization(main, main).

main([Command]) :-
    json_read_dict(user_input, In),
    term_string(Options0, In.get(options, "[]")),
    (   get_dict(rules, In, Text)
    ->  load_rules(Text), Options = [rules(given_rules) | Options0]
    ;   Options = Options0
    ),
    (   get_dict(read_with, In, Want),
        grammar_identity(Options, Identity),
        ( Identity == full -> Have = full ; Have = Identity.sha256 ),
        \+ atom_string(Have, Want)
    ->  Out = _{refused:"domain_error(grammar_of_the_kernel, options)"}
    ;   run(Command, In, Options, Out)
    ),
    json_write_dict(user_output, Out, [width(0)]),
    nl.

run(lower, _, Options, Out) :- !,
    catch(grammar_chart_lower(Options, Out), error(E, _),
          ( format(string(T), "~q", [E]), Out = _{refused:T} )).
run(encode, In, Options, _{rows:Rows, seconds:Seconds}) :- !,
    inputs(In, Inputs),
    statistics(cputime, T0),
    grammar_chart_encode(Inputs, Options, Codes),
    statistics(cputime, T1),
    Seconds is T1 - T0,
    maplist(code_json, Codes, Rows).
run(compare, In, Options,
    _{same:Same, wrong:Wrong, statuses:Statuses, swi_seconds:Seconds,
      decode_seconds:Decoding}) :- !,
    inputs(In, Inputs),
    statistics(cputime, T),
    grammar_chart_decode(Inputs, Options, In.rows, Got),
    statistics(cputime, T0),
    Decoding is T0 - T,
    maplist(parse_with(Options), Inputs, Wants),
    statistics(cputime, T1),
    Seconds is T1 - T0,
    foldl(different, Inputs, Got, Wants, Wrong, []),
    length(Inputs, Count), length(Wrong, Bad), Same is Count - Bad,
    findall(Name, ( member(result(S, _, _, _), Wants), format(atom(Name), "~w", [S]) ), Names0),
    msort(Names0, Names), clumped(Names, Pairs), dict_pairs(Statuses, _, Pairs).
run(show, In, Options, _{results:Texts}) :- !,
    inputs(In, Inputs),
    grammar_chart_decode(Inputs, Options, In.rows, Results),
    maplist([R, T]>>format(string(T), "~q", [R]), Results, Texts).
run(facts, In, Options, _{facts:Lists}) :- !,
    inputs(In, Inputs),
    grammar_facts_of(Inputs, Options, In.rows, Facts),
    maplist(maplist(maplist(fact_values)), Facts, Lists).
run(facts_tables, _, Options, Tables) :- !,
    catch(grammar_facts_tables(Options, Tables), error(E, _),
          ( format(string(T), "~q", [E]), Tables = _{refused:T} )).
run(gate_tables, _, Options, Tables) :- !,
    catch(grammar_gate_tables(Options, Tables), error(E, _),
          ( format(string(T), "~q", [E]), Tables = _{refused:T} )).
run(gate_readings, In, Options, _{readings:Readings}) :- !,
    inputs(In, Inputs),
    grammar_gate_readings(Inputs, Options, Readings).
run(rules, _, Options, _{rules:Texts, patterns:Patterns, refusals:Refusals}) :- !,
    rules_in_force(Options, Module),
    findall(T, ( Module:grammar_rule(R),
                 with_output_to(string(T), portray_clause(R)) ), Texts),
    findall(N, ( Module:grammar_rule((sentence(Tree) --> _)), functor(Tree, N, _) ), Patterns),
    findall(N, Module:grammar_rule((unsupported(N) --> _)), Refusals).
run(Command, _, _, _) :-
    domain_error(grammar_chart_command, Command).

parse_with(Options, Input, Result) :- parse_sentence(Input, Options, Result).

different(Input, Got, Want, Wrong0, Wrong) :-
    (   Got == Want -> Wrong0 = Wrong
    ;   format(string(Text), "~q: got ~q, want ~q", [Input, Got, Want]),
        Wrong0 = [Text | Wrong]
    ).

% The given grammar, kept both ways as in bounded_grammar_rules.pl: compiled as
% a DCG for SWI-Prolog, and as written for the chart.
load_rules(Text) :-
    given_rules:import(bounded_grammar_rules:agrees/3),
    setup_call_cleanup(open_string(Text, S), read_rules(S), close(S)).

read_rules(S) :-
    read_term(S, Rule, []),
    (   Rule == end_of_file -> true
    ;   assertz(given_rules:grammar_rule(Rule)),
        dcg_translate_rule(Rule, Clause),
        assertz(given_rules:Clause),
        read_rules(S)
    ).

:- dynamic given_rules:unsupported/3.

% role(h1, e1, agent, x1) as [role, e1, agent, x1], and the numbers inside
% span(0, 2) one by one. The parse's name is left out.
fact_values(Fact, [Name | Values]) :-
    Fact =.. [Name, _ | Args],
    findall(V, ( member(A, Args), ( compound(A) -> arg(_, A, V0) ; V0 = A ),
                 ( atom(V0) -> atom_string(V0, V) ; V = V0 ) ), Values).

inputs(In, Inputs) :- maplist([Text, Input]>>term_string(Input, Text), In.inputs, Inputs).

code_json(host, null).
code_json(row(Length, Ids), [Length | Ids]).
