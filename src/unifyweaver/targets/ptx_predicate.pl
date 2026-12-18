:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% ptx_predicate.pl - declare a Prolog predicate as a PTX op (first slice).
%
% See docs/proposals/PTX_PREDICATES_PROPOSAL.md. A declaration
%
%   :- ptx_predicate(tree_distance/3, [
%          inputs([a-node, b-node]),
%          outputs([dist-int]),
%          tables([parent/2]),
%          bound(max_depth(64)),
%          target(sm_75),
%          params(frozen),
%          gradient(stop)
%      ]).
%
% is validated and stored; ptx_predicate_export/2 turns it, with the facts
% of its tables, into the JSON the Python op reads
% (wam_circuit_py/ptx_tree_distance.py).
%
% First slice: only tree_distance/3 has a circuit builder, and only
% params(frozen) with gradient(stop) is accepted. gradient(by(G, wrt(Is),
% Kind)) is recognised and refused with a clear message, so a declaration
% written for the next slice fails loudly rather than silently losing its
% backward rule.
%
% Table facts for tree_distance/3: parent(Node, Parent), one per node,
% nodes numbered 1..N, the root's parent 0, every other parent an earlier
% node.
%
% Export from the command line:
%   swipl scripts/ptx_predicate_export.pl -- FILE NAME/ARITY

:- module(ptx_predicate, [
    ptx_predicate/2,          % +Name/Arity, +Options
    ptx_predicate_spec/2,     % ?Name/Arity, -Spec (dict)
    ptx_predicate_export/2    % +Name/Arity, -Dict (spec + table data)
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(http/json)).

:- dynamic declared/2.

supported(tree_distance/3).

%% ptx_predicate(+Name/Arity, +Options)
%  Validate and store a declaration. Re-declaring replaces it.
ptx_predicate(PI, Options) :-
    must_be(list, Options),
    (   PI = Name/Arity, atom(Name), integer(Arity)
    ->  true
    ;   type_error(predicate_indicator, PI)
    ),
    (   supported(PI)
    ->  true
    ;   domain_error(ptx_predicate_with_a_circuit_builder, PI)
    ),
    option_value(inputs(Inputs), Options, inputs),
    option_value(outputs(Outputs), Options, outputs),
    option_value(tables(Tables), Options, tables),
    option_value(bound(Bound), Options, bound),
    check_columns(inputs, Inputs),
    check_columns(outputs, Outputs),
    must_be(list, Tables),
    (   Bound = max_depth(D), integer(D), D >= 0
    ->  true
    ;   domain_error(bound_max_depth, Bound)
    ),
    option_or(target(Target), Options, target(sm_75)),
    (   atom(Target) -> true ; type_error(atom, Target) ),
    option_or(params(Params), Options, params(frozen)),
    (   Params == frozen
    ->  true
    ;   domain_error(first_slice_params(frozen), Params)
    ),
    option_or(gradient(Gradient), Options, gradient(stop)),
    check_gradient(Gradient),
    check_arity(PI, Inputs, Outputs),
    retractall(declared(PI, _)),
    assertz(declared(PI, spec(Inputs, Outputs, Tables, D, Target, Params, Gradient))).

option_value(Opt, Options, Name) :-
    (   memberchk(Opt, Options)
    ->  true
    ;   existence_error(ptx_predicate_option, Name)
    ).

option_or(Opt, Options, Default) :-
    (   memberchk(Opt, Options) -> true ; Opt = Default ).

check_columns(What, Cols) :-
    must_be(list, Cols),
    (   Cols \== [],
        forall(member(C, Cols), (C = N-T, atom(N), atom(T)))
    ->  true
    ;   domain_error(columns(What), Cols)
    ).

check_arity(Name/Arity, Inputs, Outputs) :-
    length(Inputs, NI),
    length(Outputs, NO),
    (   NI + NO =:= Arity
    ->  true
    ;   domain_error(arity_matches_columns(Name/Arity), NI + NO)
    ).

check_gradient(stop) :- !.
check_gradient(by(G, wrt(Is), Kind)) :- !,
    domain_error(first_slice_gradient(stop), by(G, wrt(Is), Kind)).
check_gradient(generated) :- !,
    domain_error(first_slice_gradient(stop), generated).
check_gradient(G) :-
    domain_error(ptx_gradient_mode, G).

%% ptx_predicate_spec(?Name/Arity, -Spec)
ptx_predicate_spec(PI, _{name:Name, arity:Arity, inputs:Ins, outputs:Outs,
                         tables:Tabs, max_depth:D, target:Target,
                         params:Params, gradient:Gradient}) :-
    declared(PI, spec(Inputs, Outputs, Tables, D, Target, Params, Gradient)),
    PI = Name/Arity,
    maplist(column_name, Inputs, Ins),
    maplist(column_name, Outputs, Outs),
    maplist(pi_text, Tables, Tabs).

column_name(N-_, N).
pi_text(N/A, T) :- format(atom(T), '~w/~w', [N, A]).

%% ptx_predicate_export(+Name/Arity, -Dict)
%  The spec plus the data of its tables, ready for json_write_dict/2.
ptx_predicate_export(tree_distance/3, Dict) :-
    ptx_predicate_spec(tree_distance/3, Spec),
    tree_parents(Parents),
    Dict = Spec.put(_{parents:Parents}).

%% tree_parents(-Parents)
%  user:parent(Node, Parent) facts -> [Parent of 1, Parent of 2, ...].
tree_parents(Parents) :-
    findall(N-P, user:parent(N, P), Pairs0),
    msort(Pairs0, Pairs),
    (   Pairs == []
    ->  existence_error(table_facts, parent/2)
    ;   true
    ),
    length(Pairs, N),
    numlist(1, N, Expected),
    pairs_keys_values(Pairs, Nodes, Parents),
    (   Nodes == Expected
    ->  true
    ;   domain_error(parent_facts_for_nodes_1_to_n, Nodes)
    ).
