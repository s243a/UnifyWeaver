% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
%   swipl gate_main.pl generate FACTS.pl OUTDIR           model.py and data.json from gate_spec.pl
%   swipl gate_main.pl evaluate FACTS.pl FITTED OUT.json  logits and loss for run(gate), read by SWI

:- use_module(library(main)).
:- use_module(library(http/json)).
:- use_module('../../src/unifyweaver/targets/declarative_model_spec').
:- use_module('../../src/unifyweaver/targets/declarative_model_torch').

:- initialization(main, main).
:- dynamic(gate_data:conflict/6).
:- prolog_load_context(directory, Dir), assertz(here(Dir)).

gate_data:train_query(Q) :- gate_data:conflict(Q, _, _, _, _, fit).
gate_data:query(Q) :- gate_data:conflict(Q, _, _, _, _, _).

setup(Facts, Clauses, M) :-
    dm_read_spec(Facts, Cs),
    forall(member(C, Cs), ( C = conflict(_, _, _, _, _, _) -> assertz(gate_data:C) ; domain_error(conflict_fact, C) )),
    here(Dir), directory_file_path(Dir, 'gate_spec.pl', File),
    dm_read_spec(File, Clauses),
    dm_instantiate(Clauses, gate_data, M).

main([generate, Facts, Out]) :-
    setup(Facts, Clauses, M),
    dm_torch_compile(Clauses, Py), dm_spec_hash(Clauses, Hash),
    directory_file_path(Out, 'model.py', PyFile),
    setup_call_cleanup(open(PyFile, write, S), write(S, Py), close(S)),
    findall(Q, M:query(Q), Qs),
    findall(F-Rows, ( M:frozen_expert(F), rows(M, F, Qs, Rows) ), Pairs), dict_pairs(Features, _, Pairs),
    rows(M, teacher_logit, Qs, Teacher),
    dm_load_params(M, init, Ps), answers(M, Ps, Qs, Ref),
    directory_file_path(Out, 'data.json', JFile),
    write_json(JFile, _{hash: Hash, queries: Qs, features: Features, teacher: Teacher, start: Ref}).
main([evaluate, Facts, Fitted, Out]) :-
    setup(Facts, _, M), dm_load_fitted(M, Fitted), dm_load_params(M, run(gate), Ps),
    findall(Q, M:query(Q), Qs), answers(M, Ps, Qs, Ref), write_json(Out, Ref).

rows(M, Goal, Qs, Rows) :-
    findall(Row, ( member(Q, Qs), dm_candidate_list(M, Q, Cs), dm_scores(M, Goal, Q, Cs, Row) ), Rows).

answers(M, Ps, Qs, _{logits: Rows, loss: Loss}) :- rows(M, student_logit(Ps), Qs, Rows), dm_loss(M, Ps, Loss).

write_json(File, Dict) :-
    setup_call_cleanup(open(File, write, S), json_write_dict(S, Dict, [width(0)]), close(S)).
