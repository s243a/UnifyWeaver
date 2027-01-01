:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Experimental mathematical Lean proof sidecar, deliberately not a target.
:- module(lean_sidecars, [lean_sidecar_package/3]).
:- use_module(library(apply), [maplist/2]).

% Experimental opt-in source-shape classifier. Input is parsed as data, never
% consulted, expanded, asserted, compiled, or executed. No arbitrary specs.
require(Goal, Reason) :-
    ( once(Goal) -> true ; throw(refused(Reason)) ).


%% lean_sidecar_package(+Profile, +SourceText, -Package)
% Profiles: factorial_i64, fold_add_i64, fold_sub_i64, fold_mul_i64,
% fold_sumsq_i64, sum_to_nat, sum_squares_to_nat.
% SourceText is the exact two-clause source, not a file or consulted predicate.
% Return package(Name/Arity, Profile, [file(Name, Text), ...]).
% No writes, compilation, registration, clause execution or trusted admission.
% Refusals throw refused(Reason). Output must be an unattributed variable,
% and is bound only after full validation.
lean_sidecar_package(Profile, SourceText, Package) :-
    require((var(Package), \+ attvar(Package)), output_must_be_variable),
    classify_source(Profile, SourceText, Shape),
    render_shape(Shape, Lean),
    shape_predicate(Shape, Name, Arity),
    atom_concat('UW_', Name, Module),
    atom_concat(Module, '.lean', ModelFile),
    asset_text('Pilot.lean', Library),
    asset_text('lean-toolchain', Toolchain),
    Package = package(Name/Arity, Profile,
                      [file('lean-toolchain', Toolchain), file('Pilot.lean', Library), file(ModelFile, Lean)]).

shape_predicate(factorial(Name), Name, 2).
shape_predicate(sum_to(Name), Name, 2).
shape_predicate(sum_squares_to(Name), Name, 2).
shape_predicate(fold(Name, _), Name, 3).

classify_source(Profile, Text, Shape) :-
    require((atom(Profile), memberchk(Profile, [factorial_i64, fold_add_i64, fold_sub_i64, fold_mul_i64, fold_sumsq_i64, sum_to_nat, sum_squares_to_nat])), unknown_profile),
    require(string(Text), source_must_be_string),
    string_length(Text, Len),
    require(Len =< 16384, source_too_large),
    catch(setup_call_cleanup(open_string(Text, In), read_two(In, Base, Rec), close(In)),
          error(syntax_error(_), _), throw(refused(syntax_error))),
    require(compound(Base), base_fact_required),
    compound_name_arguments(Base, Name, BaseArgs),
    require(safe_name(Name), unsafe_predicate_name),
    require(term_args(Rec, (:-), [Head, Body]), recursive_clause_required),
    require(term_args(Head, Name, Args), recursive_predicate_mismatch),
    ( Profile == factorial_i64
    -> classify_fact(Name, BaseArgs, Args, Body), Shape = factorial(Name)
    ; Profile == sum_to_nat
    -> classify_sum_to(Name, BaseArgs, Args, Body), Shape = sum_to(Name)
    ; Profile == sum_squares_to_nat
    -> classify_sum_squares_to(Name, BaseArgs, Args, Body), Shape = sum_squares_to(Name)
    ;  classify_fold(Profile, Name, BaseArgs, Args, Body, Op),
       require(profile_step(Profile, Op), profile_step_mismatch),
       Shape = fold(Name, Op)
    ),
    shape_predicate(Shape, Name, Arity),
    % Refuse system predicates of this arity. Other caller module bindings
    % are deliberately not inspected; supplied text must be standalone.
    require(\+ current_predicate(system:Name/Arity), system_predicate_collision).

profile_step(fold_add_i64, add).
profile_step(fold_sub_i64, sub).
profile_step(fold_mul_i64, mul).
profile_step(fold_sumsq_i64, sumsq).

read_two(S, Base, Rec) :-
    read_plain(S, Base),
    require(Base \== end_of_file, missing_base),
    read_plain(S, Rec),
    require(Rec \== end_of_file, missing_recursive_clause),
    read_plain(S, Third),
    require(Third == end_of_file, extra_term),
    % Ordinary literal end_of_file. must not conceal subsequent input.
    % In pinned SWI actual EOF has status at/past, token has not.
    stream_property(S, end_of_stream(Eof)),
    require(memberchk(Eof, [at, past]), literal_eof_term).

read_plain(Stream, Term) :-
    read_term(Stream, Term, [syntax_errors(error), module(lean_sidecars),
                            quasi_quotations(Quasi), cycles(false)]),
    require(Quasi == [], quasi_quotation).

safe_name(Name) :-
    atom(Name), atom_codes(Name, [C|Cs]), ascii_lower(C),
    length(Cs, N), N =< 63, maplist(name_char, Cs).
ascii_lower(C) :- C >= 0'a, C =< 0'z.
name_char(C) :- ascii_lower(C), !.
name_char(C) :- C >= 0'A, C =< 0'Z, !.
name_char(C) :- C >= 0'0, C =< 0'9, !.
name_char(0'_).

% Only inspect existing constructors and variable identity, not unification
% of unknown source variables with a pattern.
term_args(Term, Name, Args) :-
    compound(Term), compound_name_arguments(Term, Actual, Args), Actual == Name.
distinct_vars(Vars) :-
    maplist(var, Vars), sort(Vars, Sorted), length(Vars, N), length(Sorted, N).

classify_fact(Name, BaseArgs, Args, Body) :-
    require(BaseArgs = [Zero,One], factorial_arity),
    require((Zero == 0, One == 1), wrong_factorial_base),
    require(Args = [N,F], factorial_arity),
    require(distinct_vars([N,F]), factorial_head_vars),
    require((term_args(Body, ',', [Guard,Rest1]),
             term_args(Rest1, ',', [Dec,Rest2]),
             term_args(Rest2, ',', [Call,Combine])), factorial_body_shape),
    require((term_args(Guard, '>', [G1,G2]), G1 == N, G2 == 0), factorial_guard),
    require((term_args(Dec, is, [N1,Expr]), var(N1),
             term_args(Expr, '-', [D1,D2]), D1 == N, D2 == 1), factorial_decrement),
    require(term_args(Call, Name, [C1,F1]), factorial_recursive_name),
    require((C1 == N1, var(F1)), factorial_recursive_args),
    require(distinct_vars([N,F,N1,F1]), factorial_alias),
    require((term_args(Combine, is, [R,Prod]), R == F,
             term_args(Prod, '*', [L,Q]), L == N, Q == F1), factorial_combine_order).

% Mathematical Nat recurrence only; keep the established factorial classifier
% and its refusal diagnostics unchanged.
classify_sum_to(Name, BaseArgs, Args, Body) :-
    require(BaseArgs = [Zero,Sum], sum_to_arity),
    require((Zero == 0, Sum == 0), wrong_sum_to_base),
    require(Args = [N,S], sum_to_arity),
    require(distinct_vars([N,S]), sum_to_head_vars),
    require((term_args(Body, ',', [Guard,Rest1]),
             term_args(Rest1, ',', [Dec,Rest2]),
             term_args(Rest2, ',', [Call,Combine])), sum_to_body_shape),
    require((term_args(Guard, '>', [G1,G2]), G1 == N, G2 == 0), sum_to_guard),
    require((term_args(Dec, is, [N1,Expr]), var(N1),
             term_args(Expr, '-', [D1,D2]), D1 == N, D2 == 1), sum_to_decrement),
    require(term_args(Call, Name, [C1,S1]), sum_to_recursive_name),
    require((C1 == N1, var(S1)), sum_to_recursive_args),
    require(distinct_vars([N,S,N1,S1]), sum_to_alias),
    require((term_args(Combine, is, [R,Total]), R == S,
             term_args(Total, '+', [L,Q]), L == N, Q == S1), sum_to_combine_order).

% Exact mathematical Nat prefix-square recurrence; the same input variable
% must occur twice in the square, which must precede the recursive sum.
classify_sum_squares_to(Name, BaseArgs, Args, Body) :-
    require(BaseArgs = [Zero,Sum], sum_squares_to_arity),
    require((Zero == 0, Sum == 0), wrong_sum_squares_to_base),
    require(Args = [N,S], sum_squares_to_arity),
    require(distinct_vars([N,S]), sum_squares_to_head_vars),
    require((term_args(Body, ',', [Guard,Rest1]),
             term_args(Rest1, ',', [Dec,Rest2]),
             term_args(Rest2, ',', [Call,Combine])), sum_squares_to_body_shape),
    require((term_args(Guard, '>', [G1,G2]), G1 == N, G2 == 0), sum_squares_to_guard),
    require((term_args(Dec, is, [N1,Expr]), var(N1),
             term_args(Expr, '-', [D1,D2]), D1 == N, D2 == 1), sum_squares_to_decrement),
    require(term_args(Call, Name, [C1,S1]), sum_squares_to_recursive_name),
    require((C1 == N1, var(S1)), sum_squares_to_recursive_args),
    require(distinct_vars([N,S,N1,S1]), sum_squares_to_alias),
    require((term_args(Combine, is, [R,Total]), R == S,
             term_args(Total, '+', [L,Q]), term_args(L, '*', [X,Y]), X == N, Y == N, Q == S1), sum_squares_to_combine_order).

classify_fold(Profile, Name, BaseArgs, Args, Body, Op) :-
    require(BaseArgs = [Nil,A,R], fold_arity),
    require((Nil == [], var(A), A == R), wrong_fold_base),
    require(Args = [List,Acc,Result], fold_arity),
    require((nonvar(List), List = [H|T], distinct_vars([H,T,Acc,Result])), fold_head_vars),
    require(term_args(Body, ',', [Step,Call]), fold_body_shape),
    require((term_args(Step, is, [Acc1,Expr]), var(Acc1)), fold_step_shape),
    require(distinct_vars([H,T,Acc,Result,Acc1]), fold_alias),
    require((compound(Expr), compound_name_arguments(Expr, Symbol, [L,Q])), fold_step_shape),
    classify_fold_step(Profile, Symbol, L, Q, Acc, H, Op),
    require(term_args(Call, Name, [C1,C2,C3]), fold_recursive_name),
    require((C1 == T, C2 == Acc1, C3 == Result), fold_recursive_args).

% The composite step is opt-in and only the exact accumulator-first
% AST A + (H * H) with both occurrences identical to the list head
% is recognized. Preserve the old profiles' refusal behavior.
classify_fold_step(fold_sumsq_i64, Symbol, L, Q, Acc, H, sumsq) :-
    !,
    require((Symbol == '+', L == Acc,
             term_args(Q, '*', [X,Y]), X == H, Y == H),
            sumsq_operand_shape).
classify_fold_step(_, Symbol, L, Q, Acc, H, Op) :-
    require(fold_symbol(Symbol, Op), unsupported_step),
    require((L == Acc, Q == H), fold_operand_order).

fold_symbol('+', add).
fold_symbol('-', sub).
fold_symbol('*', mul).

asset_text(File, Text) :-
    source_file(lean_sidecars:asset_text(_,_), This),
    file_directory_name(This, Dir),
    atomic_list_concat([Dir, '/lean_sidecar_assets/', File], Path),
    setup_call_cleanup(open(Path, read, S, [encoding(utf8)]),
                       read_string(S, _, Text), close(S)).
render_shape(factorial(Name), Lean) :-
    atom_concat('UW_', Name, Namespace),
    asset_text('factorial.lean.in', T),
    format(string(Lean), T, [Namespace, Namespace]).
render_shape(sum_to(Name), Lean) :-
    atom_concat('UW_', Name, Namespace),
    asset_text('sum_to.lean.in', T),
    format(string(Lean), T, [Namespace, Namespace]).
render_shape(sum_squares_to(Name), Lean) :-
    atom_concat('UW_', Name, Namespace),
    asset_text('sum_squares_to.lean.in', T),
    format(string(Lean), T, [Namespace, Namespace]).
render_shape(fold(Name, sumsq), Lean) :-
    !,
    atom_concat('UW_', Name, Namespace),
    asset_text('sumsq.lean.in', T),
    format(string(Lean), T, [Namespace, Namespace]).
render_shape(fold(Name, Op), Lean) :-
    atom_concat('UW_', Name, Namespace),
    operation(Op, Symbol, LibraryStep, Spec),
    asset_text('fold.lean.in', T),
    format(string(Lean), T, [Namespace, Symbol, LibraryStep, Spec, Namespace]).
operation(add, '+', addStep, 'PrefixSumsFit').
operation(sub, '-', subStep, 'PrefixDifferencesFit').
operation(mul, '*', mulStep, 'PrefixProductsFit').
