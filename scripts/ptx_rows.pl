:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% ptx_rows.pl - command line for the slice 2 row lowering
% (src/unifyweaver/targets/ptx_row_lower.pl) and its SWI oracle
% (ptx_row_oracle.pl). Python's wam_circuit_py/ptx_rows.py calls it.
%
%   swipl scripts/ptx_rows.pl lower  < in.json > export.json
%   swipl scripts/ptx_rows.pl oracle < in.json > results.json
%   swipl scripts/ptx_rows.pl plan   < in.json > plan.json
%   swipl scripts/ptx_rows.pl group  < in.json > group.json
%
% in.json:
%   {"program": ["file.pl", ...],      clauses and directives, read as terms
%    "program_text": "...",             optional, more clauses as text
%    "facts": "root(1). parent(2, 1).", the loaded facts, as text
%    "predicate": "near/4",
%    "options": {"ids": 7, "max_depth": 64, "passes": 2},   optional
%                                       (passes / levels_per_pass: note §8;
%                                        max_ops / plan_work: note §9;
%                                        in_kernel / trips: note §11;
%                                        in_kernel false: §11.10;
%                                        list_pack "store" or "select":
%                                        §10.7;
%                                        list_reads "guarded" or "all":
%                                        §10.7;
%                                        max_items: §10.10;
%                                        widths, {"broader/4": 3}:
%                                        PTX_STEPPED_PADDING_DESIGN.md)
%    "rows": [[4, 5, 2], ...]}          oracle only
%
% oracle also takes "bounds": "off" (lift ptx_bound/2, the host tier of
% the method policy) and "inference_limit": L in options.
%
% plan writes ptx_predicate_plan/5's plan (the method policy, note
% section 4), or {"refused": "<reason>"} when no GPU method is available.
%
% group writes ptx_group_plan/5's plan for the group named by "group"
% (instead of "predicate"), or {"refused": "<reason>"} (note section 12).
%
% lower writes the export dict, or {"refused": "<reason>"} when the
% classifier, a load check or the lowering refuses. oracle writes
% {"results": [{"status": "ok", "outputs": [...], "bad": 0}, ...]} with
% status ok, fail, check_failed or incomplete (a bad row is status ok with bad > 0,
% the op's contract).

:- use_module(library(http/json)).
:- use_module(library(main)).
:- use_module('../src/unifyweaver/targets/ptx_body_shape').
:- use_module('../src/unifyweaver/targets/ptx_row_lower').
:- use_module('../src/unifyweaver/targets/ptx_row_oracle').
:- use_module('../src/unifyweaver/targets/ptx_fact_load').
:- use_module('../src/unifyweaver/targets/ptx_predicate').
:- use_module('../src/unifyweaver/targets/ptx_group').

:- initialization(main, main).

main([group]) :- !,
    json_read_dict(user_input, In),
    program(In, Program),
    text_terms(In.get(facts, ""), Facts),
    atom_string(Name, In.group),
    options(In, Options0),
    exclude(oracle_only_option, Options0, Options),
    catch(ptx_group_plan(Name, Program, Facts, Options, Out),
          error(E, _),
          ( refusal_text(E, T), Out = _{refused:T} )),
    json_write_dict(user_output, Out, [width(0)]),
    nl.
main([Cmd]) :-
    json_read_dict(user_input, In),
    program(In, Program),
    text_terms(In.get(facts, ""), Facts),
    term_string(PI, In.predicate),
    options(In, Options),
    run(Cmd, PI, Program, Facts, Options, In, Out),
    json_write_dict(user_output, Out, [width(0)]),
    nl.

run(lower, PI, Program, Facts, Options, _, Out) :- !,
    catch(( ptx_row_lower(PI, Program, Facts, Options, Out) ),
          error(E, _),
          ( refusal_text(E, T), Out = _{refused:T} )).
run(oracle, PI, Program, Facts, Options0, In, _{results:Rs}) :- !,
    ptx_body_shape(PI, Program, Report),
    Report.mode =.. [_|Mode],
    (   memberchk(ids(_), Options0) -> Options1 = Options0
    ;   ptx_fact_load:ptx_program_tables(Program, PIs),
        findall(PI1-Rows, ( member(PI1, PIs), table_rows(PI1, Program, Facts, Rows) ), Tables),
        ptx_row_id_domain(Program, Tables, [], N), Options1 = [ids(N)|Options0]
    ),
    Options = [mode(Mode)|Options1],
    maplist(oracle_row(PI, Program, Facts, Options), In.rows, Rs).
run(plan, PI, Program, Facts, Options0, _, Out) :- !,
    exclude(oracle_only_option, Options0, Options),
    catch(( ptx_predicate_plan(PI, Program, Facts, Options, Out) ),
          error(E, _),
          ( refusal_text(E, T), Out = _{refused:T} )).
run(Cmd, _, _, _, _, _, _) :-
    domain_error(ptx_rows_command, Cmd).

oracle_row(PI, Program, Facts, Options, Row, Out) :-
    ptx_row_oracle(PI, Program, Facts, Options, Row, R),
    result_json(R, Out).

result_json(ok(Outs), _{status:ok, outputs:Js, bad:0}) :- maplist(output_json, Outs, Js).
result_json(fail, _{status:fail, outputs:[], bad:0}).
result_json(bad(P), _{status:ok, outputs:[], bad:P}).
result_json(check_failed, _{status:check_failed, outputs:[], bad:0}).
result_json(incomplete, _{status:incomplete, outputs:[], bad:0}).

% A list's element that is a flat term (note §10.9) is the list of its fields.
output_json(O, J) :- ( is_list(O) -> maplist(element_json, O, J) ; J = O ).

element_json(E, J) :- ( compound(E) -> compound_name_arguments(E, _, J) ; J = E ).

refusal_text(E, T) :- format(string(T), "~q", [E]).

table_rows(N/A, Program, Facts, Rows) :-
    findall(F, ( ( member(F, Program) ; member(F, Facts) ),
                 F \= (:- _), F \= (_ :- _), functor(F, N, A) ), Rows).

program(In, Program) :-
    findall(Ts, ( member(F, In.get(program, [])), read_file_terms(F, Ts) ), Tss),
    append(Tss, P1),
    text_terms(In.get(program_text, ""), P2),
    append(P1, P2, Program).

read_file_terms(File, Terms) :-
    setup_call_cleanup(open(File, read, S), read_all(S, Terms), close(S)).

text_terms(Text, Terms) :-
    setup_call_cleanup(open_string(Text, S), read_all(S, Terms), close(S)).

read_all(S, Terms) :-
    read_term(S, T, []),
    (   T == end_of_file -> Terms = []
    ;   Terms = [T|Rest], read_all(S, Rest)
    ).

options(In, Options) :-
    O = In.get(options, _{}),
    forall(get_dict(Key, O, _),
           (   option_key(Key) -> true ; domain_error(ptx_rows_option, Key) )),
    findall(ids(N), ( get_dict(ids, O, N0), ( N0 == null -> N = none ; N = N0 ) ), O1),
    findall(max_depth(K), get_dict(max_depth, O, K), O2),
    findall(loop(passes(P)), get_dict(passes, O, P), O3),
    findall(loop(levels_per_pass(L)), get_dict(levels_per_pass, O, L), O4),
    findall(loop(max_ops(N)), get_dict(max_ops, O, N), O5),
    findall(plan_work(W), get_dict(plan_work, O, W), O6),
    % in_kernel: true asks for the in-kernel loop; false keeps host passes
    % under max_ops (note §11.10); absent, max_ops picks the in-kernel loop.
    findall(M, ( get_dict(in_kernel, O, B), in_kernel_json(B, M) ), O7),
    findall(loop(trips), get_dict(trips, O, true), O8),
    findall(bounds(off), get_dict(bounds, O, "off"), O9),
    findall(inference_limit(L), get_dict(inference_limit, O, L), O10),
    findall(list_pack(P), ( get_dict(list_pack, O, P0), atom_string(P, P0) ), O11),
    findall(list_reads(P), ( get_dict(list_reads, O, P0), atom_string(P, P0) ), O12),
    findall(max_items(N), get_dict(max_items, O, N), O13),
    findall(widths(Ws), ( get_dict(widths, O, D), dict_pairs(D, _, Ps),
                          findall(PI-W, ( member(T-W, Ps), term_to_atom(PI, T) ), Ws) ), O14),
    append([O1, O2, O3, O4, O5, O6, O7, O8, O9, O10, O11, O12, O13, O14], Options).

% Every key options/2 reads; any other is refused, never ignored.
option_key(ids).
option_key(max_depth).
option_key(passes).
option_key(levels_per_pass).
option_key(max_ops).
option_key(plan_work).
option_key(in_kernel).
option_key(trips).
option_key(bounds).
option_key(inference_limit).
option_key(list_pack).
option_key(list_reads).
option_key(max_items).
option_key(widths).

in_kernel_json(true, loop(in_kernel)) :- !.
in_kernel_json(false, loop(host_passes)) :- !.
in_kernel_json(B, _) :- domain_error(in_kernel, B).

oracle_only_option(bounds(_)).
oracle_only_option(inference_limit(_)).
