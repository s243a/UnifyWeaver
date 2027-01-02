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
% Two kinds of declaration:
%
% * A predicate with a named circuit builder (tree_distance/3 only, so
%   far) keeps the first slice's checks: inputs, outputs, tables and
%   bound are required, only params(frozen) with gradient(stop) is
%   accepted, and gradient(by(G, wrt(Is), Kind)) is recognised and
%   refused with a clear message, so a declaration written for a later
%   slice fails loudly rather than silently losing its backward rule.
%   Table facts: parent(Node, Parent), one per node, nodes numbered
%   1..N, the root's parent 0, every other parent an earlier node.
%
% * Any other predicate is accepted by classifying its clauses, not by
%   name (docs/proposals/PTX_PREDICATE_BODIES.md, sections 4 and 6). Its
%   declaration lists the methods to try, in order:
%
%     :- ptx_predicate(near/4, [
%            inputs([a-node, b-node, k-int]),     % optional, checked
%            outputs([t-int]),                    % against the mode
%            methods([lowered(rows),              % the clauses' row kernel
%                     wam([step_budget(10000)]),  % the WAM circuit
%                     host(swi)])                 % the checked wrapper only
%        ]).
%
%   The default list is [lowered(rows), host(swi)]; wam(Opts) is a
%   diagnostic tier, planned only when listed ([dot] on #4561). Its modes,
%   tables and bounds come from the program's own directives (mode/1,
%   ptx_table/2, ptx_bound/2, ...), as the classifier reads them, so
%   tables(_) and bound(_) are refused here. ptx_predicate_plan/5 runs
%   the method list against the clauses and the loaded facts: each
%   method is available or skipped with its reason, and a predicate with
%   no available GPU method (lowered or WAM) is refused before anything
%   runs. host(swi) must come last; it is never part of the no-sync op
%   ([dot], note section 4): only the checked wrapper calls it, for the
%   rows that every GPU method left incomplete.
%
% * tree_distance/3, the named builder, has a method list too
%   (section 4, "tree_distance/3 on the method list"):
%
%     :- ptx_predicate(tree_distance/3, [..., bound(max_depth(64)),
%            methods([named(builder),        % #4498's kernel, to its bound
%                     parent_walk([]),       % ptx_tree_walk.pl, from clauses
%                     host(swi)])]).         % the checked wrapper only
%
%   named(builder | ancestry) is the named kernel, built on the whole
%   tree: a row with a node deeper than the bound is incomplete, not a
%   refused tree. parent_walk(Opts) lowers ptx_tree_walk.pl's
%   walk_distance/3 (the addendum's parent walk, written as clauses) with
%   its bound set to max_depth(K) (default: the tree's depth) and, unless
%   Opts give loop(_) options, the in-kernel loop. host(swi) runs the same
%   walk in SWI with the bound lifted. ptx_predicate_plan/5 plans it.
%
% Export from the command line (named builders):
%   swipl scripts/ptx_predicate_export.pl -- FILE NAME/ARITY
% Plan a classified predicate:
%   swipl scripts/ptx_rows.pl plan < in.json > plan.json

:- module(ptx_predicate, [
    ptx_predicate/2,          % +Name/Arity, +Options
    ptx_predicate_spec/2,     % ?Name/Arity, -Spec (dict)
    ptx_predicate_export/2,   % +Name/Arity, -Dict (spec + table data)
    ptx_predicate_plan/5,     % +Name/Arity, +Program, +Facts, +Options, -Plan
    ptx_predicate_inputs/3,   % +Name/Arity, +Program, -Inputs
    ptx_default_methods/1     % -Methods
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(http/json)).
:- use_module(ptx_body_shape, [ptx_body_shape/3]).
:- use_module(ptx_row_lower, [ptx_row_lower/5, ptx_row_source/1, ptx_row_options/3,
                               ptx_row_widths/2]).
:- use_module(wam_circuit_target, [compile_predicate_to_circuit/3]).
:- use_module(ptx_fact_load, [ptx_check_obligations/2]).

:- dynamic declared/2.

% Predicates with a named circuit builder (wam_circuit_py/ptx_tree_distance.py).
named_builder(tree_distance/3).

%% ptx_predicate(+Name/Arity, +Options)
%  Validate and store a declaration. Re-declaring replaces it.
ptx_predicate(PI, Options) :-
    must_be(list, Options),
    check_pi(PI),
    (   named_builder(PI)
    ->  named_declaration(PI, Options)
    ;   generic_declaration(PI, Options, Decl),
        retractall(declared(PI, _)),
        assertz(declared(PI, Decl))
    ).

check_pi(PI) :-
    (   PI = Name/Arity, atom(Name), integer(Arity), Arity >= 0
    ->  true
    ;   type_error(predicate_indicator, PI)
    ).

named_declaration(PI, Options) :-
    named_spec(PI, Options, Spec),
    retractall(declared(PI, _)),
    assertz(declared(PI, Spec)).

named_spec(PI, Options, spec(Inputs, Outputs, Tables, D, Target, Params, Gradient, Methods)) :-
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
    named_default_methods(PI, Default),
    option_or(methods(Methods), Options, methods(Default)),
    check_named_methods(PI, Methods).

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
ptx_predicate_spec(PI, Spec) :-
    declared(PI, Decl),
    PI = Name/Arity,
    spec_dict(Decl, Name, Arity, Spec).

spec_dict(spec(Inputs, Outputs, Tables, D, Target, Params, Gradient, Methods), Name, Arity,
          _{name:Name, arity:Arity, inputs:Ins, outputs:Outs,
            tables:Tabs, max_depth:D, target:Target,
            params:Params, gradient:Gradient, methods:Ms}) :-
    maplist(column_name, Inputs, Ins),
    maplist(column_name, Outputs, Outs),
    maplist(pi_text, Tables, Tabs),
    maplist(term_text, Methods, Ms).
spec_dict(generic(Inputs, Outputs, Methods, Target, Params, Gradient), Name, Arity,
          _{name:Name, arity:Arity, inputs:Ins, outputs:Outs,
            methods:Ms, target:Target, params:Params,
            gradient:Gradient}) :-
    optional_names(Inputs, Ins),
    optional_names(Outputs, Outs),
    maplist(term_text, Methods, Ms).

optional_names(none, null) :- !.
optional_names(Cols, Names) :- maplist(column_name, Cols, Names).

column_name(N-_, N).
pi_text(N/A, T) :- format(atom(T), '~w/~w', [N, A]).

%% ptx_predicate_export(+Name/Arity, -Dict)
%  The spec plus the data of its tables, ready for json_write_dict/2.
ptx_predicate_export(tree_distance/3, Dict) :-
    ptx_predicate_spec(tree_distance/3, Spec),
    tree_parents(Parents),
    Dict = Spec.put(_{parents:Parents}).
ptx_predicate_export(PI, _) :-
    \+ named_builder(PI),
    domain_error(ptx_named_builder(use(ptx_predicate_plan/5)), PI).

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

% ---------------------------------------------------------------------------
% Predicates classified from their clauses: the method policy
% (docs/proposals/PTX_PREDICATE_BODIES.md, section 4).

%% ptx_default_methods(-Methods)
% wam(Opts) is left out: no row op runs WAM circuits yet, so its compile
% would only report why it was skipped ([dot] on #4561). List it to see that.
ptx_default_methods([lowered(rows), host(swi)]).

default_inference_limit(10000000).

generic_declaration(PI, Options, generic(Inputs, Outputs, Methods, Target, Params, Gradient)) :-
    must_be(list, Options),
    forall(member(O, Options), generic_option(O)),
    option_or(inputs(Inputs), Options, inputs(none)),
    option_or(outputs(Outputs), Options, outputs(none)),
    (   Inputs == none -> true ; check_generic_columns(inputs, Inputs) ),
    (   Outputs == none -> true ; check_generic_columns(outputs, Outputs) ),
    (   Inputs \== none, Outputs \== none
    ->  check_arity(PI, Inputs, Outputs)
    ;   true
    ),
    ptx_default_methods(Default),
    option_or(methods(Methods), Options, methods(Default)),
    check_methods(PI, Methods),
    option_or(target(Target), Options, target(sm_75)),
    (   atom(Target) -> true ; type_error(atom, Target) ),
    option_or(params(Params), Options, params(frozen)),
    (   Params == frozen
    ->  true
    ;   domain_error(first_slice_params(frozen), Params)
    ),
    option_or(gradient(Gradient), Options, gradient(stop)),
    check_gradient(Gradient).

% A generic declaration names its interface and methods only: modes,
% tables and bounds are the program's own directives, which the
% classifier reads. An option it does not know is refused, so a typo
% can't silently fall back to the defaults.
generic_option(V) :- var(V), !, instantiation_error(V).
generic_option(inputs(_)) :- !.
generic_option(outputs(_)) :- !.
generic_option(methods(_)) :- !.
generic_option(target(_)) :- !.
generic_option(params(_)) :- !.
generic_option(gradient(_)) :- !.
generic_option(tables(_)) :- !,
    domain_error(generic_tables_from_directive(ptx_table/2), tables).
generic_option(bound(_)) :- !,
    domain_error(generic_bound_from_directive(ptx_bound/2), bound).
generic_option(O) :-
    domain_error(ptx_predicate_option, O).

check_generic_columns(What, Cols) :-
    must_be(list, Cols),
    (   forall(member(C, Cols), (nonvar(C), C = N-T, atom(N), atom(T)))
    ->  true
    ;   domain_error(columns(What), Cols)
    ).

%% check_methods(+PI, +Methods)
%  Each method at most once, host(swi) last, and at least one GPU method.
%  lowered(rows, Opts) may come several times, each wider than the one
%  before (wider_methods/3, and effective_widths/2 with the plan's options).
check_methods(PI, Methods) :-
    must_be(list, Methods),
    (   Methods == [] -> domain_error(ptx_methods_nonempty, Methods) ; true ),
    maplist(check_method, Methods),
    maplist(method_kind, Methods, Kinds0),
    wider_methods(Methods, Kinds0, Kinds),
    (   sort(Kinds, Unique), same_length(Unique, Kinds)
    ->  true
    ;   domain_error(ptx_methods_each_once, Methods)
    ),
    (   memberchk(host, Kinds), \+ last(Kinds, host)
    ->  domain_error(ptx_method_host_last, Methods)
    ;   true
    ),
    (   member(K, Kinds), K \== host
    ->  true
    ;   domain_error(ptx_methods_with_a_gpu_method(PI), Methods)
    ).

% wider_methods(+Methods, +Kinds0, -Kinds): several lowered methods in a row
% count as one kind when each has widths([..]) at least as large as the one
% before for every table, and a larger one for some. A table left out of
% widths has its full width, so a method without widths ends the run. A row
% that one leaves incomplete then always has a wider one to go to
% (PTX_STEPPED_PADDING_DESIGN.md).
wider_methods([M1, M2|Ms], [lowered, lowered|Ks0], Ks) :-
    lowered_widths(M1, W1), W1 \== [], !,
    (   lowered_widths(M2, W2), wider(W1, W2)
    ->  wider_methods([M2|Ms], [lowered|Ks0], Ks)
    ;   domain_error(ptx_lowered_methods_each_wider, [M1, M2])
    ).
wider_methods([_|Ms], [K|Ks0], [K|Ks]) :- !,
    wider_methods(Ms, Ks0, Ks).
wider_methods([], [], []).

lowered_widths(lowered(rows), []).
lowered_widths(lowered(rows, Opts), Ws) :- ptx_row_widths(Opts, Ws).

wider(W1, W2) :-
    W1 \== W2,
    forall(member(T-B, W2), ( memberchk(T-A, W1), A =< B )).

% effective_widths(+Methods, +PlanOptions): the same for the options that the
% methods run with (ptx_row_options/3). A lowered(rows) takes the plan's
% widths([..]), so it may be no wider than the method before it. A row skips
% the methods that its keys are too wide for, so nothing but the width may
% decide how it ends: the other settings are the same in all, but for those
% that change a kernel's size and no row's result. loop(max_ops(_)) is none of
% them: what it gives a kernel depends on the kernel's size.
effective_widths(Methods, Plan) :-
    findall(O, ( member(M, Methods), method_kind(M, lowered),
                 ( M = lowered(rows, Own) -> true ; Own = [] ),
                 ptx_row_options(Own, Plan, O) ), Os),
    (   Os = [_, _|_]
    ->  forall(nextto(A, B, Os), check_wider(A, B))
    ;   true
    ).

check_wider(A, B) :-
    ptx_row_widths(A, WA), ptx_row_widths(B, WB),
    (   wider(WA, WB) -> true ; domain_error(ptx_lowered_methods_each_wider, [A, B]) ),
    exclude(size_option, A, A1), exclude(size_option, B, B1),
    sort(A1, S), sort(B1, S2),
    (   S == S2, \+ memberchk(loop(max_ops(_)), S)
    ->  true
    ;   domain_error(ptx_lowered_methods_differ_by_width_only, [A, B])
    ).

size_option(widths(_)).
size_option(max_items(_)).
size_option(list_pack(_)).
size_option(list_reads(_)).

check_method(M) :- var(M), !, instantiation_error(M).
check_method(lowered(rows)) :- !.
check_method(lowered(rows, Opts)) :- !,
    ptx_row_source(Opts).
check_method(wam(Opts)) :- !,
    must_be(list, Opts),
    maplist(check_wam_option, Opts).
check_method(host(swi)) :- !.
check_method(host(swi, Opts)) :- !,
    must_be(list, Opts),
    maplist(check_host_option, Opts).
check_method(M) :-
    domain_error(ptx_method, M).

method_kind(lowered(_), lowered).
method_kind(lowered(_, _), lowered).
method_kind(wam(_), wam).
method_kind(host(_), host).
method_kind(host(_, _), host).

% WAM tier options: the addendum's step_budget(N) and resumable, and the
% circuit compiler's own sizes (wam_circuit_target.pl).
check_wam_option(O) :- var(O), !, instantiation_error(O).
check_wam_option(resumable) :- !.
check_wam_option(O) :-
    O =.. [Name, N],
    wam_size_option(Name, _), !,
    must_be(positive_integer, N).
check_wam_option(O) :-
    domain_error(ptx_wam_option, O).

wam_size_option(step_budget, max_steps).
wam_size_option(heap_size, heap_size).
wam_size_option(reg_size, reg_size).
wam_size_option(deref_k, deref_k).
wam_size_option(max_env, max_env).
wam_size_option(max_pdl, max_pdl).
wam_size_option(max_functors, max_functors).
wam_size_option(max_y, max_y).

check_host_option(O) :- var(O), !, instantiation_error(O).
check_host_option(inference_limit(N)) :- !, must_be(positive_integer, N).
check_host_option(O) :- domain_error(ptx_host_option, O).

%% ptx_predicate_plan(+PI, +Program, +Facts, +Options, -Plan)
%  Run PI's method list against its clauses (Program: clauses and
%  directives, read as terms) and the loaded Facts. The declaration is
%  the program's `:- ptx_predicate(PI, Opts)`, else one made with
%  ptx_predicate/2, else the default method list. Options are the row
%  lowering's (ids(N), loop(...), ...); where a lowered(rows, Opts) method
%  makes the same setting, its own holds (ptx_row_options/3).
%
%  Plan: _{predicate, target, methods}, methods in the declared order,
%  each _{method, kind, status} with status "available" or "skipped"
%  (and reason). An available lowered(rows) carries its export; host(swi)
%  its inference_limit. Refused, before anything runs, when no GPU method
%  (lowered or wam) is available: error(ptx_no_gpu_method(PI, Skipped), _).
ptx_predicate_plan(PI, Program, Facts, Options, Plan) :-
    check_pi(PI),
    must_be(list, Program),
    must_be(list, Facts),
    ptx_row_source(Options),
    (   named_builder(PI)
    ->  named_plan(PI, Program, Facts, Options, Plan)
    ;   generic_plan(PI, Program, Facts, Options, Plan)
    ).

generic_plan(PI, Program, Facts, Options, Plan) :-
    plan_declaration(PI, Program, generic(Inputs, Outputs, Methods, Target, _, _)),
    ptx_body_shape(PI, Program, Report),
    check_interface(PI, Report, Inputs, Outputs),
    effective_widths(Methods, Options),
    maplist(plan_method(PI, Program, Facts, Options, Report), Methods, Entries),
    (   member(E, Entries), E.kind \== host, E.status == available
    ->  true
    ;   findall(Meth-Why, ( member(E, Entries), get_dict(status, E, skipped),
                            get_dict(method, E, Meth), get_dict(reason, E, Why) ), Skipped),
        throw(error(ptx_no_gpu_method(PI, Skipped), context(ptx_predicate_plan/5, _)))
    ),
    term_text(PI, PIText),
    Plan = _{predicate:PIText, target:Target, methods:Entries}.

plan_declaration(PI, Program, Decl) :-
    findall(O, member((:- ptx_predicate(PI, O)), Program), Os),
    (   Os = [Opts]
    ->  generic_declaration(PI, Opts, Decl)
    ;   Os = [_, _|_]
    ->  domain_error(one_ptx_predicate_declaration, PI)
    ;   declared(PI, Decl), Decl = generic(_, _, _, _, _, _)
    ->  true
    ;   ptx_default_methods(Ms),
        Decl = generic(none, none, Ms, sm_75, frozen, stop)
    ).

%% ptx_predicate_inputs(+PI, +Program, -Inputs)
%  The inputs([Name-Type, ...]) that a classified predicate declares, or
%  none.
ptx_predicate_inputs(PI, Program, Inputs) :-
    plan_declaration(PI, Program, generic(Inputs, _, _, _, _, _)).

% Declared columns must match the declared mode, when both are given.
check_interface(PI, Report, Inputs, Outputs) :-
    (   get_dict(mode, Report, Mode), compound(Mode),
        Mode =.. [_|Ms], forall(member(X, Ms), (X == (+) ; X == (-)))
    ->  include(==(+), Ms, Ps), length(Ps, NI),
        include(==(-), Ms, Os), length(Os, NO),
        column_count(Inputs, NI, inputs, PI),
        column_count(Outputs, NO, outputs, PI)
    ;   true
    ).

column_count(none, _, _, _) :- !.
column_count(Cols, N, What, PI) :-
    length(Cols, L),
    (   L =:= N -> true ; domain_error(columns_match_mode(PI, What, N), L) ).

plan_method(PI, Program, Facts, Options, Report, M, Entry) :-
    term_text(M, Text),
    method_kind(M, Kind),
    plan_method_(Kind, M, PI, Program, Facts, Options, Report, Result),
    (   Result = available(Extra)
    ->  Entry = _{method:Text, kind:Kind, status:available}.put(Extra)
    ;   Result = skipped(Why),
        term_text(Why, WhyText),
        Entry = _{method:Text, kind:Kind, status:skipped, reason:WhyText}
    ).

% lowered(rows): the row kernel compiled from the clauses. A predicate
% with a named method is a parity check for this lowering, never a
% production tier (note section 4, [dot]).
plan_method_(lowered, M, PI, Program, Facts, Options, Report, Result) :-
    (   M = lowered(rows, Own) -> true ; Own = [] ),
    ptx_row_options(Own, Options, LOpts),
    (   Report.role == parity_check
    ->  Result = skipped(parity_check_only(named_method))
    ;   Report.verdict \== lowerable
    ->  Result = skipped(classifier(Report.verdict))
    ;   catch(( ptx_row_lower(PI, Program, Facts, LOpts, Export)
              -> Result = available(_{export:Export})
              ;  Result = skipped(lowering_failed)
              ),
              error(E, _),
              Result = skipped(E))
    ).
% wam(Opts): the WAM circuit (wam_circuit_target.pl). It compiles
% single-clause predicates without built-ins; when it does, no row op
% runs WAM circuits yet (addendum section 5: resume and per-row state),
% so the method is skipped either way, with the reason.
plan_method_(wam, wam(Opts), PI, Program, Facts, _, _, Result) :-
    findall(CO, ( member(O, Opts), O =.. [Name, N], wam_size_option(Name, CName),
                  CO =.. [CName, N] ), COpts),
    setup_call_cleanup(
        load_program_module(Program, Facts, Mod),
        catch(( compile_predicate_to_circuit(PI, [module(Mod)|COpts], _)
              -> Result = skipped(no_resumable_wam_row_runner)
              ;  Result = skipped(wam_compile_failed)
              ),
              error(E, _),
              Result = skipped(E)),
        cleanup_program_module(Mod)).
% host(swi): the checked wrapper's last tier, SWI with the recursion
% bounds lifted (ptx_row_oracle.pl, bounds(off)) and an inference limit;
% a row past the limit stays incomplete.
plan_method_(host, M, _, _, _, _, _, available(_{inference_limit:L})) :-
    default_inference_limit(L0),
    (   M = host(swi, Opts), memberchk(inference_limit(L1), Opts) -> L = L1 ; L = L0 ).

load_program_module(Program, Facts, M) :-
    gensym(ptx_predicate_plan_m, M),
    forall(member(C, Program), add_program_clause(M, C)),
    forall(member(F, Facts), assertz(M:F)).

add_program_clause(M, (:- dynamic(Spec))) :- !, M:dynamic(Spec).
add_program_clause(_, (:- _)) :- !.
add_program_clause(M, C) :- assertz(M:C).

cleanup_program_module(M) :-
    forall(( current_predicate(M:N/A), functor(H, N, A),
             \+ predicate_property(M:H, imported_from(_)) ),
           abolish(M:N/A)).

term_text(T, S) :- format(string(S), "~q", [T]).

% ---------------------------------------------------------------------------
% tree_distance/3 on the method list (PTX_PREDICATE_BODIES.md section 4,
% "tree_distance/3 on the method list").

named_default_methods(tree_distance/3, [named(builder), parent_walk([]), host(swi)]).

% The parent walk's default lowering when its options give no loop(_):
% the in-kernel loop (note section 11) with 16 levels a trip, so the
% kernel's size does not grow with the walk's bound.
walk_default_loop([loop(in_kernel), loop(levels_per_pass(16))]).

%% check_named_methods(+PI, +Methods)
%  Each kind at most once, host(swi) last, and a GPU method (named or
%  parent_walk).
check_named_methods(PI, Methods) :-
    must_be(list, Methods),
    (   Methods == [] -> domain_error(ptx_methods_nonempty, Methods) ; true ),
    maplist(check_named_method, Methods),
    maplist(named_method_kind, Methods, Kinds),
    (   sort(Kinds, Unique), same_length(Unique, Kinds)
    ->  true
    ;   domain_error(ptx_methods_each_once, Methods)
    ),
    (   memberchk(host, Kinds), \+ last(Kinds, host)
    ->  domain_error(ptx_method_host_last, Methods)
    ;   true
    ),
    (   member(K, Kinds), K \== host
    ->  true
    ;   domain_error(ptx_methods_with_a_gpu_method(PI), Methods)
    ).

check_named_method(M) :- var(M), !, instantiation_error(M).
check_named_method(named(L)) :- !,
    (   var(L) -> instantiation_error(L)
    ;   memberchk(L, [builder, ancestry]) -> true
    ;   L == bsearch
    % No CPU simulator, and its path rows are only as wide as the bound.
    ->  domain_error(ptx_named_lowering_on_method_list(builder_or_ancestry), L)
    ;   domain_error(ptx_named_lowering, L)
    ).
check_named_method(parent_walk(Opts)) :- !,
    must_be(list, Opts),
    maplist(check_walk_option, Opts),
    ptx_row_source(Opts).
check_named_method(host(swi)) :- !.
check_named_method(host(swi, Opts)) :- !,
    must_be(list, Opts),
    maplist(check_host_option, Opts).
check_named_method(M) :-
    domain_error(ptx_named_method, M).

check_walk_option(O) :- var(O), !, instantiation_error(O).
check_walk_option(max_depth(K)) :- !, must_be(nonneg, K).
check_walk_option(loop(_)) :- !.           % checked by ptx_row_source/1
check_walk_option(O) :- domain_error(ptx_parent_walk_option, O).

named_method_kind(named(_), named).
named_method_kind(parent_walk(_), parent_walk).
named_method_kind(host(_), host).
named_method_kind(host(_, _), host).

%% named_plan(+PI, +Program, +Facts, +Options, -Plan)
%  The plan for tree_distance/3. The tree is root/1 and parent/2 facts
%  (Program's ground facts and Facts), as the addendum's definition and
%  the parent walk read them; parent(R, 0) with no root/1 fact is read as
%  root(R), as tree_distance_decl.pl writes it. The tree is checked as
%  ptx_tree/2 checks it (valid_tree/0) before anything else. The bound K
%  is the declaration's bound(max_depth(K)), or the options' max_depth(K),
%  or the program's ptx_bound(anc/2, max_depth(K)).
%
%  Plan: _{predicate, target, methods, ids, max_depth, tree_depth,
%  deep_nodes, walk}. ids is the node count N; deep_nodes counts the
%  nodes deeper than K; walk is _{program_text, predicate, facts}: the
%  walk's clauses as read (ptx_tree_walk.pl, beside this module) and the
%  tree, what the host tier reads, so a saved plan needs no file.
%  - named(L): available with _{lowering, parents, max_depth}, or skipped
%    when the IDs are not numbered root first (node 1 the root, every
%    parent an earlier node: what #4498's kernels read), or when a table
%    offset would pass 2^24 (builder: N * (K + 1); ancestry:
%    N * (depth + 1)).
%  - parent_walk(Opts): available with its export and max_depth, or
%    skipped when an available named method before it leaves it no row
%    (the builder with no node deeper than K, or the ancestry lowering,
%    whose chain is as wide as the tree), or with the row lowering's
%    refusal.
%  - host(swi[, Opts]): available with its inference_limit.
named_plan(PI, Program, Facts, Options, Plan) :-
    named_plan_declaration(PI, Program, Decl),
    (   Decl = spec(_, _, _, DeclK, Target, _, _, Methods)
    ->  true
    ;   named_default_methods(PI, Methods), DeclK = none, Target = sm_75
    ),
    named_bound(PI, Program, Options, DeclK, K),
    tree_facts(Program, Facts, Roots, Parents),
    ptx_check_obligations([load_check(tree(root/1, parent/2))],
                          [root/1-Roots, parent/2-Parents]),
    tree_shape(Roots, Parents, Tree),
    Tree = tree(N, Root, ParentList, Depths, TopDown),
    max_list(Depths, D),
    include(<(K), Depths, DeepDs), length(DeepDs, Deep),
    walk_program_file(WalkFile),
    read_program(WalkFile, WalkTerms),
    append(Roots, Parents, WalkFacts),
    Ctx = _{pi:PI, n:N, root:Root, parents:ParentList, top_down:TopDown,
            max_depth:K, tree_depth:D, deep:Deep, walk_terms:WalkTerms,
            walk_facts:WalkFacts, options:Options},
    foldl(named_plan_method(Ctx), Methods, Entries, false, _),
    (   member(E, Entries), E.kind \== host, E.status == available
    ->  true
    ;   findall(Meth-Why, ( member(E, Entries), get_dict(status, E, skipped),
                            get_dict(method, E, Meth), get_dict(reason, E, Why) ), Skipped),
        throw(error(ptx_no_gpu_method(PI, Skipped), context(ptx_predicate_plan/5, _)))
    ),
    term_text(PI, PIText),
    facts_text(WalkFacts, FactsText),
    % The walk's clauses as the plan read them (bounded by the walk's own
    % bound, or the tree's depth), so the host tier and a saved plan need
    % no file.
    (   member(WE, Entries), get_dict(kind, WE, parent_walk), get_dict(max_depth, WE, KW0)
    ->  KW = KW0
    ;   KW = D
    ),
    maplist(set_walk_bound(KW), WalkTerms, WalkProgram),
    clauses_text(WalkProgram, WalkText),
    Plan = _{predicate:PIText, target:Target, methods:Entries, ids:N, max_depth:K,
             tree_depth:D, deep_nodes:Deep,
             walk:_{program_text:WalkText, predicate:"walk_distance/3", facts:FactsText}}.

named_plan_declaration(PI, Program, Decl) :-
    findall(O, member((:- ptx_predicate(PI, O)), Program), Os),
    (   Os = [Opts]
    ->  named_spec(PI, Opts, Decl)
    ;   Os = [_, _|_]
    ->  domain_error(one_ptx_predicate_declaration, PI)
    ;   declared(PI, Decl)
    ->  true
    ;   Decl = none
    ).

named_bound(PI, Program, Options, DeclK, K) :-
    (   memberchk(max_depth(OptK), Options) -> true ; OptK = none ),
    (   DeclK \== none, OptK \== none, DeclK =\= OptK
    ->  domain_error(ptx_named_bound_agrees(PI, bound(max_depth(DeclK))), max_depth(OptK))
    ;   DeclK \== none
    ->  K = DeclK
    ;   OptK \== none
    ->  K = OptK
    ;   member((:- ptx_bound(anc/2, max_depth(K))), Program)
    ->  true
    ;   existence_error(ptx_named_bound(PI), max_depth)
    ),
    must_be(nonneg, K).

% root/1 and parent/2 rows: Program's ground facts, then Facts.
tree_facts(Program, Facts, Roots, Parents) :-
    append(Program, Facts, All),
    findall(root(R), ( member(F, All), F = root(R), ground(F) ), Roots0),
    findall(parent(C, P), ( member(F, All), F = parent(C, P), ground(F) ), Parents0),
    (   Roots0 == [],
        findall(C, member(parent(C, 0), Parents0), [R])
    ->  Roots = [root(R)],
        exclude(==(parent(R, 0)), Parents0, Parents)
    ;   Roots = Roots0, Parents = Parents0
    ).

% tree_shape(+Roots, +Parents, -tree(N, Root, ParentList, Depths, TopDown))
% for a tree that passed the tree check: nodes 1..N, ParentList[i] the
% parent of node i (0 for the root), Depths[i] its depth, TopDown true
% when node 1 is the root and every parent is an earlier node.
tree_shape([root(Root)], Parents, tree(N, Root, ParentList, Depths, TopDown)) :-
    findall(C-P, member(parent(C, P), Parents), CPs),
    msort([Root-0|CPs], Pairs),
    length(Pairs, N),
    pairs_values(Pairs, ParentList),
    (   Root =:= 1, forall(member(C-P, CPs), P < C) -> TopDown = true ; TopDown = false ),
    list_to_assoc(Pairs, Up),
    empty_assoc(Memo0),
    numlist(1, N, Nodes),
    depths(Nodes, Up, Memo0, Depths).

depths([], _, _, []).
depths([X|Xs], Up, Memo0, [D|Ds]) :-
    depth_of(X, Up, Memo0, Memo1, D),
    depths(Xs, Up, Memo1, Ds).

% Climb to a node whose depth is known, or to the root (depth 0), then
% set the depths of the climbed nodes on the way down: iterative, so a
% deep chain does not recurse deeply, and each node is climbed once.
depth_of(X, Up, Memo0, Memo, D) :-
    climb_known(X, Up, Memo0, [], Path, Base),
    foldl([Y, B0-M0, B-M]>>( B is B0 + 1, put_assoc(Y, M0, B, M) ),
          Path, Base-Memo0, D-Memo).

% Path: the climbed nodes, nearest the known one first; Base: the depth
% above the first of them (-1 when it is the root).
climb_known(X, Up, Memo, Acc, Path, Base) :-
    (   get_assoc(X, Memo, B)
    ->  Path = Acc, Base = B
    ;   get_assoc(X, Up, 0)
    ->  Path = [X|Acc], Base = -1
    ;   get_assoc(X, Up, P),
        climb_known(P, Up, Memo, [X|Acc], Path, Base)
    ).

named_plan_method(Ctx, M, Entry, NamedBefore0, NamedBefore) :-
    term_text(M, Text),
    named_method_kind(M, Kind),
    named_method_(Kind, M, Ctx, NamedBefore0, Result),
    (   Result = available(Extra)
    ->  Entry = _{method:Text, kind:Kind, status:available}.put(Extra),
        (   NamedBefore0 \== false
        ->  NamedBefore = NamedBefore0
        ;   Kind == named, M = named(ancestry)
        ->  NamedBefore = no_row_left(M)                 % the chain is as wide as the tree
        ;   Kind == named, Ctx.deep =:= 0
        ->  NamedBefore = no_node_past(max_depth(Ctx.max_depth))
        ;   NamedBefore = NamedBefore0
        )
    ;   Result = skipped(Why),
        term_text(Why, WhyText),
        Entry = _{method:Text, kind:Kind, status:skipped, reason:WhyText},
        NamedBefore = NamedBefore0
    ).

named_method_(named, named(L), Ctx, _, Result) :-
    fp32_exact(M),
    N = Ctx.n,
    (   Ctx.top_down \== true
    ->  Result = skipped(named_needs_root_first_ids)
    ;   L == builder, N * (Ctx.max_depth + 1) > M
    ->  Result = skipped(too_large(N, max_depth(Ctx.max_depth)))
    ;   L == ancestry, N * (Ctx.tree_depth + 1) > M
    ->  Result = skipped(too_large(N, tree_depth(Ctx.tree_depth)))
    ;   Result = available(_{lowering:L, parents:Ctx.parents, max_depth:Ctx.max_depth})
    ).
named_method_(parent_walk, parent_walk(Opts), Ctx, NamedBefore, Result) :-
    (   NamedBefore \== false
    ->  Result = skipped(NamedBefore)
    ;   (   memberchk(max_depth(KW), Opts) -> true ; KW = Ctx.tree_depth ),
        exclude([O]>>(O = max_depth(_)), Opts, Own0),
        exclude([O]>>(O = max_depth(_)), Ctx.options, Rest),
        (   ( member(loop(_), Own0) ; member(loop(_), Rest) )
        ->  Own = Own0
        ;   walk_default_loop(Own)
        ),
        ptx_row_options(Own, Rest, LOpts),
        maplist(set_walk_bound(KW), Ctx.walk_terms, Program),
        catch(( ptx_row_lower(walk_distance/3, Program, Ctx.walk_facts, LOpts, Export)
              -> Result = available(_{export:Export, max_depth:KW})
              ;  Result = skipped(lowering_failed)
              ),
              error(E, _),
              Result = skipped(E))
    ).
named_method_(host, M, _, _, available(_{inference_limit:L})) :-
    default_inference_limit(L0),
    (   M = host(swi, Opts), memberchk(inference_limit(L1), Opts) -> L = L1 ; L = L0 ).

fp32_exact(16777216).

read_program(File, Terms) :-
    setup_call_cleanup(open(File, read, S), read_terms(S, Terms), close(S)).

% The parent walk's directives with both recursions bounded by KW.
set_walk_bound(KW, (:- ptx_bound(PI, max_depth(_))), (:- ptx_bound(PI, max_depth(KW)))) :- !.
set_walk_bound(_, T, T).

read_terms(S, Terms) :-
    read_term(S, T, []),
    (   T == end_of_file -> Terms = [] ; Terms = [T|Rest], read_terms(S, Rest) ).

% The canonical walk, beside this module (examples/ptx_rows/tree_walk.pl
% is a copy, kept equal by tests/test_ptx_tree_distance_methods.py).
walk_program_file(File) :-
    module_property(ptx_predicate, file(MF)),
    file_directory_name(MF, Dir),
    directory_file_path(Dir, 'ptx_tree_walk.pl', File).

clauses_text(Clauses, Text) :-
    with_output_to(string(Text),
                   forall(member(C, Clauses), portray_clause(C))).

facts_text(Facts, Text) :-
    with_output_to(string(Text),
                   forall(member(F, Facts), format("~q. ", [F]))).
