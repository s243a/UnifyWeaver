:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% multicall_linear_recursion.pl - Multi-call linear recursion compiler
% Handles predicates with multiple independent recursive calls (e.g., fibonacci)
% Strategy: Memoize each independent call

:- module(multicall_linear_recursion, [
    is_multicall_linear_recursive/1,      % +Pred/Arity - Detect pattern
    can_compile_multicall_linear/1,       % +Pred/Arity - Check compilability
    compile_multicall_linear_recursion/3, % +Pred/Arity, +Options, -Code
    extract_goal_from_body/2,             % +Body, -Goal (shared with target plugins)
    find_aggregation_expr/2,              % +Body, -Expr (shared with target plugins)
    test_multicall_linear/0               % Test predicate
]).

:- use_module(library(lists)).
:- use_module(library(debug)).
:- use_module('../target_registry', [ensure_target_for_hooks/1]).
:- use_module('pattern_matchers').

%% compile_multicall_pattern/6 is multifile - targets register their own clauses.
%% compile_multicall_pattern(+Target, +PredStr, +BaseClauses, +RecClauses, +MemoEnabled, -Code)
:- multifile compile_multicall_pattern/6.

%% ============================================
%% PATTERN DETECTION
%% ============================================

%% is_multicall_linear_recursive(+Pred/Arity)
%  Detect multi-call linear recursion pattern
%  Criteria:
%  1. Multiple recursive calls (2+) per clause
%  2. Calls are independent (no shared variables between them)
%  3. NOT structural decomposition (numeric input like fibonacci)
%  4. Arity = 2 (input/output pattern)
is_multicall_linear_recursive(Pred/Arity) :-
    % Must be binary
    Arity =:= 2,

    functor(Head, Pred, Arity),
    findall(clause(Head, Body), user:clause(Head, Body), Clauses),

    % Must have at least one recursive clause
    member(clause(_, SomeBody), Clauses),
    contains_call_to(SomeBody, Pred),

    % Check that head doesn't use structural decomposition
    % (fibonacci(N, F) is OK, tree_sum([V,L,R], Sum) is NOT)
    forall(member(clause(RecHead, RecBody), Clauses), (
        \+ contains_call_to(RecBody, Pred)  % Skip non-recursive clauses
        ;
        (   contains_call_to(RecBody, Pred),
            \+ has_structural_head_in_recursive(RecHead)
        )
    )),

    % Must have 2+ recursive calls
    member(clause(_, RecBody), Clauses),
    contains_call_to(RecBody, Pred),
    count_recursive_calls(RecBody, Pred, Count),
    Count >= 2,

    % Calls should be independent (no shared variables)
    % For now, we trust this - can add explicit check later
    true.

%% has_structural_head_in_recursive(+Head)
%  Check if head uses structural pattern (like [V,L,R])
has_structural_head_in_recursive(Head) :-
    Head =.. [_Pred|Args],
    Args = [FirstArg|_],
    is_structural_input(FirstArg).

%% is_structural_input(+Term)
%  Check if input argument is structural (list decomposition)
%  IMPORTANT: Must check nonvar first to avoid unifying with uninstantiated variables
is_structural_input(Term) :-
    nonvar(Term),
    (   Term = [_,_,_|_], !         % 3+ element list
    ;   Term = [_,_], !              % 2 element list
    ;   Term = [_|T],                % [H|T] with non-var T
        nonvar(T),
        T \= []
    ).

%% can_compile_multicall_linear(+Pred/Arity)
%  Check if we can compile this as multi-call linear recursion
can_compile_multicall_linear(Pred/Arity) :-
    is_multicall_linear_recursive(Pred/Arity).

%% ============================================
%% CODE GENERATION
%% ============================================

%% compile_multicall_linear_recursion(+Pred/Arity, +Options, -BashCode)
%  Compile multi-call linear recursion with memoization
%  Works for predicates like fibonacci that make multiple independent calls
compile_multicall_linear_recursion(Pred/Arity, Options, Code) :-
    format('  Compiling multi-call linear recursion: ~w/~w~n', [Pred, Arity]),

    atom_string(Pred, PredStr),
    functor(Head, Pred, Arity),

    % Get clauses
    findall(clause(Head, Body), user:clause(Head, Body), Clauses),

    % Separate base and recursive cases
    % Need module qualification for partition's meta-call
    partition(multicall_linear_recursion:is_recursive_for_pred(Pred), Clauses, RecClauses, BaseClauses),

    % Determine memoization strategy from options
    (   member(unique(false), Options) ->
        MemoEnabled = false
    ;   MemoEnabled = true
    ),

    % Determine target
    (   member(target(Target), Options) -> true
    ;   Target = bash
    ),
    debug(recursion_compile, 'Target: ~w', [Target]),
    ensure_target_for_hooks(Target),

    % Generate code - delegate to multifile
    (   compile_multicall_pattern(Target, PredStr, BaseClauses, RecClauses, MemoEnabled, Code) ->
        true
    ;   format('Error: No multicall linear recursion support for target ~w~n', [Target]),
        fail
    ).

%% ============================================
%% BASH CODE GENERATORS (registered as multifile)
%% ============================================

compile_multicall_pattern(bash, PredStr, BaseClauses, RecClauses, MemoEnabled, BashCode) :-
    generate_multicall_bash(PredStr, BaseClauses, RecClauses, MemoEnabled, BashCode).

%% is_recursive_for_pred(+Pred, +Clause)
is_recursive_for_pred(Pred, clause(_, Body)) :-
    contains_call_to(Body, Pred).

%% generate_multicall_bash(+PredStr, +BaseClauses, +RecClauses, +MemoEnabled, -BashCode)
%  Generate bash code for multi-call linear recursion
generate_multicall_bash(PredStr, BaseClauses, RecClauses, MemoEnabled, BashCode) :-
    % Ensure we have at least one base clause (structure validated later)
    BaseClauses = [clause(_BaseHead, _)|_],

    % Extract recursive case info
    RecClauses = [clause(RecHead, RecBody)|_],
    RecHead =.. [Pred, _InputVar, _OutputVar],

    % Find recursive calls and aggregation
    % Use Pred (atom) not PredStr (string) for functor/3
    findall(Call, (extract_goal_from_body(RecBody, Call), functor(Call, Pred, 2)), RecCalls),
    find_aggregation_expr(RecBody, AggExpr),

    % Generate memo declaration
    (   MemoEnabled = true ->
        format(string(MemoDecl), '# Memoization table~ndeclare -gA ~w_memo~n~n', [PredStr])
    ;   MemoDecl = ''
    ),

    % Generate base case handling for ALL base clauses
    findall(BaseCaseCode,
        (   member(clause(BHead, _), BaseClauses),
            BHead =.. [_P, BInput, BOutput],
            format(string(BaseCaseCode), '    # Base case: ~w~n    if [[ "$n" == "~w" ]]; then~n        echo "~w"~n        return 0~n    fi~n',
                [BInput, BInput, BOutput])
        ),
        BaseCaseCodes),
    atomic_list_concat(BaseCaseCodes, '\n', BaseCase),

    % Generate memo check (if enabled)
    (   MemoEnabled = true ->
        format(string(MemoCheck), '    # Check memo~n    if [[ -n "${~w_memo[$n]}" ]]; then~n        echo "${~w_memo[$n]}"~n        return 0~n    fi~n',
            [PredStr, PredStr])
    ;   MemoCheck = ''
    ),

    % Generate recursive calls (for fibonacci: fib(n-1) and fib(n-2))
    length(RecCalls, NumCalls),
    generate_recursive_calls(PredStr, NumCalls, RecCallsCode),

    % Generate aggregation (for fibonacci: F1 + F2)
    generate_aggregation(AggExpr, NumCalls, AggCode),

    % Generate memo store (if enabled)
    (   MemoEnabled = true ->
        format(string(MemoStore), '    # Store in memo~n    ~w_memo["$n"]="$result"~n', [PredStr])
    ;   MemoStore = ''
    ),

    % Assemble complete function
    format(string(BashCode), '#!/bin/bash
# ~w - multi-call linear recursion with memoization
# Pattern: Multiple independent recursive calls (e.g., fibonacci)

~w~w() {
    local n="$1"

~w
~w
    # Recursive calls
~w
    # Aggregate results
~w

~w    echo "$result"
}
',
        [PredStr, MemoDecl, PredStr, BaseCase, MemoCheck, RecCallsCode, AggCode, MemoStore]).

%% extract_goal_from_body(+Body, -Goal)
extract_goal_from_body(Goal, Goal) :-
    compound(Goal),
    \+ Goal = (_,_),
    \+ Goal = (_;_).
extract_goal_from_body((A, _), Goal) :- extract_goal_from_body(A, Goal).
extract_goal_from_body((_, B), Goal) :- extract_goal_from_body(B, Goal).

%% find_aggregation_expr(+Body, -Expr)
%  Find the aggregation expression (e.g., F is F1 + F2)
find_aggregation_expr((A, _), Expr) :-
    A = (_ is Expr), !.
find_aggregation_expr((_, B), Expr) :-
    find_aggregation_expr(B, Expr).

%% generate_recursive_calls(+PredStr, +NumCalls, -Code)
%  Generate bash code for recursive calls
generate_recursive_calls(PredStr, 2, Code) :-
    format(string(Code), '    local result1=$( ~w $(( n - 1 )) )~n    local result2=$( ~w $(( n - 2 )) )~n',
        [PredStr, PredStr]).

%% generate_aggregation(+Expr, +NumCalls, -Code)
%  Generate aggregation code
generate_aggregation(_ + _, 2, Code) :-
    format(string(Code), '    local result=$(( result1 + result2 ))~n', []).
generate_aggregation(_ * _, 2, Code) :-
    format(string(Code), '    local result=$(( result1 * result2 ))~n', []).

%% ============================================
%% TESTS
%% ============================================

test_multicall_linear :-
    writeln('=== MULTI-CALL LINEAR RECURSION TESTS ==='),

    % Setup output directory
    (   exists_directory('output/advanced') -> true
    ;   make_directory('output/advanced')
    ),

    % Define fibonacci
    abolish_if_exists(test_fib/2),
    assertz(user:test_fib(0, 0)),
    assertz(user:test_fib(1, 1)),
    assertz(user:(test_fib(N, F) :-
        N > 1,
        N1 is N - 1,
        N2 is N - 2,
        test_fib(N1, F1),
        test_fib(N2, F2),
        F is F1 + F2
    )),

    % Test 1: Pattern detection
    writeln('Test 1: Detect fibonacci as multi-call linear'),
    (   is_multicall_linear_recursive(test_fib/2) ->
        writeln('  ✓ PASS - fibonacci detected')
    ;   writeln('  ✗ FAIL - should detect fibonacci')
    ),

    % Test 2: Compile to bash
    writeln('Test 2: Compile fibonacci (multi-call linear) to bash'),
    (   can_compile_multicall_linear(test_fib/2),
        compile_multicall_linear_recursion(test_fib/2, [target(bash)], MCBashCode) ->
        write_output_file('output/advanced/fib_multicall.sh', MCBashCode),
        writeln('  ✓ Compiled to output/advanced/fib_multicall.sh (bash)')
    ;   writeln('  ✗ FAIL - bash compilation failed')
    ),

    % Test 3: Compile to R
    writeln('Test 3: Compile fibonacci (multi-call linear) to R'),
    (   compile_multicall_linear_recursion(test_fib/2, [target(r)], MCRCode) ->
        write_output_file('output/advanced/fib_multicall.R', MCRCode),
        writeln('  ✓ Compiled to output/advanced/fib_multicall.R (r)')
    ;   writeln('  ✗ FAIL - R compilation failed')
    ),

    % Test 4: Compile to Lua
    writeln('Test 4: Compile fibonacci (multi-call linear) to Lua'),
    (   compile_multicall_linear_recursion(test_fib/2, [target(lua)], MCLuaCode) ->
        write_output_file('output/advanced/fib_multicall.lua', MCLuaCode),
        writeln('  ✓ Compiled to output/advanced/fib_multicall.lua (lua)')
    ;   writeln('  ✗ FAIL - Lua compilation failed')
    ),

    % Test 5: Compile to C
    writeln('Test 5: Compile fibonacci (multi-call linear) to C'),
    (   compile_multicall_linear_recursion(test_fib/2, [target(c)], MCCCode) ->
        write_output_file('output/advanced/fib_multicall.c', MCCCode),
        writeln('  ✓ Compiled to output/advanced/fib_multicall.c (c)')
    ;   writeln('  ✗ FAIL - C compilation failed')
    ),

    % Test 6: Compile to Haskell
    writeln('Test 6: Compile fibonacci (multi-call linear) to Haskell'),
    (   compile_multicall_linear_recursion(test_fib/2, [target(haskell)], MCHsCode) ->
        write_output_file('output/advanced/fib_multicall.hs', MCHsCode),
        writeln('  ✓ Compiled to output/advanced/fib_multicall.hs (haskell)')
    ;   writeln('  ✗ FAIL - Haskell compilation failed')
    ),

    % Test 7: Compile to Java
    writeln('Test 7: Compile fibonacci (multi-call linear) to Java'),
    (   compile_multicall_linear_recursion(test_fib/2, [target(java)], MCJavaCode) ->
        write_java_file('output/advanced', MCJavaCode)
    ;   writeln('  ✗ FAIL - Java compilation failed')
    ),

    % Test 8: Compile to Elixir
    writeln('Test 8: Compile fibonacci (multi-call linear) to Elixir'),
    (   compile_multicall_linear_recursion(test_fib/2, [target(elixir)], MCExCode) ->
        write_output_file('output/advanced/fib_multicall.exs', MCExCode),
        writeln('  ✓ Compiled to output/advanced/fib_multicall.exs (elixir)')
    ;   writeln('  ✗ FAIL - Elixir compilation failed')
    ),

    % Test 9: Compile to F#
    writeln('Test 9: Compile fibonacci (multi-call linear) to F#'),
    (   compile_multicall_linear_recursion(test_fib/2, [target(fsharp)], MCFsCode) ->
        write_output_file('output/advanced/fib_multicall.fs', MCFsCode),
        writeln('  ✓ Compiled to output/advanced/fib_multicall.fs (fsharp)')
    ;   writeln('  ✗ FAIL - F# compilation failed')
    ),

    writeln('=== TESTS COMPLETE ===').

%% Helper to write output files
write_output_file(Path, Content) :-
    open(Path, write, Stream),
    write(Stream, Content),
    close(Stream).

%% Write Java file using class name from generated code
write_java_file(Dir, Code) :-
    (   sub_string(Code, B, _, _, "public class "),
        B1 is B + 13,
        sub_string(Code, B1, _, _, Rest),
        sub_string(Rest, SpacePos, 1, _, " "),
        sub_string(Rest, 0, SpacePos, _, ClassName)
    ->  atomic_list_concat([Dir, '/', ClassName, '.java'], FilePath),
        open(FilePath, write, Stream),
        write(Stream, Code),
        close(Stream),
        format('  ✓ Compiled to ~w (java)~n', [FilePath])
    ;   writeln('  ✗ FAIL - could not extract Java class name from generated code')
    ).

abolish_if_exists(Pred/Arity) :-
    (   current_predicate(Pred/Arity) ->
        abolish(Pred/Arity)
    ;   true
    ).
