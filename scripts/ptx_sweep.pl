:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% ptx_sweep.pl - command line for ptx_closure_sweep.pl, which
% wam_circuit_py/ptx_sweep.py calls.
%
%   swipl scripts/ptx_sweep.pl lower  < in.json > sweep.json
%   swipl scripts/ptx_sweep.pl pick   < in.json > pick.json
%   swipl scripts/ptx_sweep.pl plan   < in.json > plan.json
%   swipl scripts/ptx_sweep.pl oracle < in.json > counts.json
%   swipl scripts/ptx_sweep.pl oracles < in.json > many.json
%
% in.json:
%   {"program": ["file.pl", ...],      clauses and directives, read as terms
%    "program_text": "...",            optional, more of them as text
%    "predicate": "span/2",
%    "count": "exact",                 optional
%    "pick": "closest/2",              plan only, with the build that run/4 names
%    "build": "cpu",
%    "facts": "broader(1, 2). ...",    oracle only
%    "nodes": 7}                       oracle only
%
% lower writes the sweep and pick the pick with its sweep, or {"refused":
% "<reason>"}. oracle writes {"counts": [...]}, the program's own answers for the
% nodes 1 to "nodes", null for none; oracles does so for each of "cases", a list
% of {"facts", "nodes"}. plan is ptx_closure_search.pl's ptx_update_plan/5.

:- use_module(library(http/json)).
:- use_module(library(main)).
:- use_module('../src/unifyweaver/targets/ptx_closure_sweep').
:- use_module('../src/unifyweaver/targets/ptx_closure_search').

:- initialization(main, main).

main([Cmd]) :-
    json_read_dict(user_input, In),
    findall(Ts, ( member(F, In.get(program, [])), file_terms(F, Ts) ), Tss),
    text_terms(In.get(program_text, ""), More),
    append(Tss, P1), append(P1, More, Program),
    term_string(PI, In.predicate),
    run(Cmd, PI, Program, In, Out),
    json_write_dict(user_output, Out, [width(0)]),
    nl.

run(lower, PI, Program, In, Out) :- !,
    findall(count(C), ( get_dict(count, In, S), term_string(C, S) ), Options),
    or_refused(ptx_closure_sweep(PI, Program, Options, Out), Out).
run(pick, PI, Program, _, Out) :- !,
    or_refused(ptx_closure_pick(PI, Program, Out), Out).
run(plan, PI, Program, In, Out) :- !,
    term_string(Pick, In.pick), atom_string(Build, In.build),
    or_refused(ptx_update_plan(PI, Pick, Program, Build, Out), Out).
run(oracles, PI, Program, In, _{counts:All}) :- !,
    findall(Counts, ( member(C, In.cases), text_terms(C.facts, Facts), ptx_sweep_oracle(PI, Program, Facts, C.nodes, Counts) ), All).
run(oracle, PI, Program, In, _{counts:Counts}) :- !,
    text_terms(In.facts, Facts),
    ptx_sweep_oracle(PI, Program, Facts, In.nodes, Counts).
run(Cmd, _, _, _, _) :- domain_error(ptx_sweep_command, Cmd).

or_refused(Goal, Out) :-
    catch(Goal, error(ptx_sweep_refused(R), _),
          ( format(string(T), "~q", [R]), Out = _{refused:T} )).

file_terms(File, Ts) :-
    setup_call_cleanup(open(File, read, S), read_all(S, Ts), close(S)).

text_terms(Text, Ts) :-
    setup_call_cleanup(open_string(Text, S), read_all(S, Ts), close(S)).

read_all(S, Ts) :-
    read_term(S, T, []),
    (   T == end_of_file -> Ts = [] ; Ts = [T|R], read_all(S, R) ).
