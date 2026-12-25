:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% ptx_group.pl - predicates called together on the same rows
% (docs/proposals/PTX_PREDICATE_BODIES.md, section 12).
%
%   :- ptx_group(ancestry,
%          [near(a, b, k, _), weighted_distance(a, b, w, _)],
%          []).
%
% Each member is a goal. An input is an atom, the name of a group column:
% the same atom in two members is the same column, row by row. An output is
% a variable of its own. So this group is called on the columns a, b, k and
% w, and both members ask for the distance between a and b, which the group
% launches once (wam_circuit_py/ptx_group.py).
%
% The members keep their own declarations, method lists, outputs and
% statuses. There are no group options yet: any is refused, so a size limit
% written here can't be ignored. tree_distance/3, the named builder, is a
% launch that members share, not a member itself.

:- module(ptx_group, [
    ptx_group/3,               % +Name, +Goals, +Options
    ptx_group_plan/5           % +Name, +Program, +Facts, +Options, -Plan
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(ptx_body_shape, [ptx_body_shape/3]).
:- use_module(ptx_predicate, [ptx_predicate_plan/5, ptx_predicate_inputs/3]).

:- dynamic declared_group/2.

%% ptx_group(+Name, +Goals, +Options)
%  Check and store a declaration. Re-declaring replaces it.
ptx_group(Name, Goals, Options) :-
    check_group(Name, Goals, Options),
    retractall(declared_group(Name, _)),
    assertz(declared_group(Name, Goals)).

check_group(Name, Goals, Options) :-
    must_be(atom, Name),
    must_be(list, Options),
    (   Options = [O|_] -> domain_error(ptx_group_option, O) ; true ),
    must_be(list, Goals),
    (   Goals == [] -> domain_error(ptx_group_members_nonempty, Goals) ; true ),
    maplist(check_goal, Goals),
    % Every output is a variable of its own: a repeated one would feed an
    % output to another member, or test two outputs for equality.
    findall(x, ( member(G, Goals), arg(_, G, A), var(A) ), Vs),
    term_variables(Goals, Distinct),
    (   same_length(Vs, Distinct)
    ->  true
    ;   domain_error(ptx_group_outputs_each_once, Goals)
    ),
    maplist(goal_label, Goals, Labels),
    (   sort(Labels, Unique), same_length(Unique, Labels)
    ->  true
    ;   domain_error(ptx_group_members_each_once, Labels)
    ).

check_goal(G) :- var(G), !, instantiation_error(G).
check_goal(G) :-
    must_be(compound, G),
    (   arg(P, G, A), nonvar(A), \+ atom(A)
    ->  domain_error(ptx_group_column(P), A)
    ;   true
    ).

%% ptx_group_plan(+Name, +Program, +Facts, +Options, -Plan)
%  The plan of group Name: the program's `:- ptx_group(Name, Goals, [])`,
%  else one made with ptx_group/3. Options are the plan's, as in
%  ptx_predicate_plan/5, and apply to every member.
%
%  Plan: _{group, columns, members}: the columns in order of first use, and
%  each member _{goal, columns, plan}: its text, the column of each head
%  input in head order, and its ptx_predicate_plan/5 plan. A member whose
%  plan is refused refuses the group:
%  error(ptx_group_member_refused(Goal, Why), _).
ptx_group_plan(Name, Program, Facts, Options, _{group:Name, columns:Columns, members:Members}) :-
    must_be(atom, Name),
    must_be(list, Program),
    findall(Gs-Os, member((:- ptx_group(Name, Gs, Os)), Program), Decls),
    (   Decls = [Goals-GroupOptions]
    ->  check_group(Name, Goals, GroupOptions)
    ;   Decls = [_, _|_]
    ->  domain_error(one_ptx_group_declaration, Name)
    ;   declared_group(Name, Goals)
    ->  true
    ;   existence_error(ptx_group, Name)
    ),
    maplist(plan_member(Program, Facts, Options), Goals, Members, Typed),
    append(Typed, ColumnTypes),
    check_column_types(ColumnTypes),
    findall(C, member(C-_, ColumnTypes), Cs),
    list_to_set(Cs, Columns).

plan_member(Program, Facts, Options, G, _{goal:Label, columns:Columns, plan:Plan}, Typed) :-
    functor(G, Name, Arity),
    PI = Name/Arity,
    goal_label(G, Label),
    (   PI == tree_distance/3
    ->  domain_error(ptx_group_member_not_the_named_builder, Label)
    ;   true
    ),
    ptx_body_shape(PI, Program, Report),
    (   compound(Report.mode)
    ->  Report.mode =.. [_|Mode]
    ;   refuse(Label, no_mode(PI))
    ),
    G =.. [_|Args],
    findall(P-M-A, ( nth1(P, Mode, M), nth1(P, Args, A) ), Cells),
    maplist(check_cell(Label), Cells),
    findall(A, member(_-(+)-A, Cells), Columns),
    (   Columns == [] -> domain_error(ptx_group_member_with_inputs, Label) ; true ),
    catch(ptx_predicate_plan(PI, Program, Facts, Options, Plan),
          error(Why, _),
          refuse(Label, Why)),
    ptx_predicate_inputs(PI, Program, Declared),
    (   Declared == none
    ->  findall(C-any, member(C, Columns), Typed)
    ;   findall(C-T, ( nth1(I, Columns, C), nth1(I, Declared, _-T) ), Typed)
    ).

refuse(Label, Why) :-
    throw(error(ptx_group_member_refused(Label, Why), _)).

check_cell(Label, P-M-A) :-
    (   M == (+), var(A) -> domain_error(ptx_group_input_column(Label, P), A)
    ;   M == (-), nonvar(A) -> domain_error(ptx_group_output_variable(Label, P), A)
    ;   true
    ).

% One column holds one kind of value: two members that declare different
% types for it (inputs([a-node, ...])) don't mean the same column.
check_column_types(ColumnTypes) :-
    findall(C-T, ( member(C-T, ColumnTypes), T \== any ), Known0),
    sort(Known0, Known),
    (   append(_, [C-T1, C-T2|_], Known)
    ->  domain_error(ptx_group_column_type(C), [T1, T2])
    ;   true
    ).

% near(a,b,k,_), as written; the outputs' variables have no names.
goal_label(G, Label) :-
    G =.. [Name|Args],
    findall(T, ( member(A, Args), ( var(A) -> T = '_' ; format(atom(T), '~q', [A]) ) ), Ts),
    atomic_list_concat(Ts, ',', Inner),
    format(string(Label), '~q(~w)', [Name, Inner]).
