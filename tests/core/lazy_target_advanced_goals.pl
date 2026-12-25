:- encoding(utf8).
% Fresh-process goals for advanced entry-point lazy-load pins.
% NO ensure_target_for_hooks fallbacks: each goal must take the intended
% compilation path (can_compile_* / compile_* succeeds with distinctive
% multifile-dispatch markers in the generated code).

:- module(lazy_target_advanced_goals, [
    goal_advanced_recursive_go/0,
    goal_predicate_group_go/0,
    goal_linear_python/0,
    goal_tail_lua/0,
    goal_tree_java/0,
    goal_mutual_r/0,
    goal_multicall_rust/0,
    goal_direct_go/0
]).

must_contain(Code, Marker) :-
    atom_string(Code, S),
    atom_string(Marker, M),
    (   sub_string(S, _, _, _, M)
    ->  true
    ;   format(user_error, 'Missing marker ~w in code:~n~w~n', [M, S]),
        fail
    ).

setup_factorial :-
    retractall(user:factorial(_, _)),
    assertz(user:(factorial(0, 1))),
    assertz(user:(factorial(N, F) :- N > 0, N1 is N - 1, factorial(N1, F1), F is N * F1)).

goal_advanced_recursive_go :-
    setup_factorial,
    use_module('src/unifyweaver/core/advanced/advanced_recursive_compiler'),
    \+ module_property(go_target, file(_)),
    advanced_recursive_compiler:compile_advanced_recursive(
        factorial/2, [target(go)], Code),
    module_property(go_target, file(_)),
    must_contain(Code, "package "),
    halt(0).

goal_predicate_group_go :-
    setup_factorial,
    use_module('src/unifyweaver/core/advanced/advanced_recursive_compiler'),
    \+ module_property(go_target, file(_)),
    advanced_recursive_compiler:compile_predicate_group(
        [factorial/2], [target(go)], Code),
    module_property(go_target, file(_)),
    must_contain(Code, "package "),
    halt(0).

goal_linear_python :-
    setup_factorial,
    use_module('src/unifyweaver/core/advanced/linear_recursion'),
    \+ module_property(python_target, file(_)),
    linear_recursion:can_compile_linear_recursion(factorial/2),
    linear_recursion:compile_linear_recursion(
        factorial/2, [target(python)], Code),
    module_property(python_target, file(_)),
    (   must_contain(Code, "def ")
    ;   must_contain(Code, "factorial")
    ),
    halt(0).

goal_tail_lua :-
    retractall(user:count_items(_, _, _)),
    assertz(user:(count_items([], Acc, Acc))),
    assertz(user:(count_items([_|T], Acc, N) :-
                    Acc1 is Acc + 1, count_items(T, Acc1, N))),
    use_module('src/unifyweaver/core/advanced/tail_recursion'),
    \+ module_property(lua_target, file(_)),
    tail_recursion:can_compile_tail_recursion(count_items/3),
    tail_recursion:compile_tail_recursion(
        count_items/3, [target(lua)], Code),
    module_property(lua_target, file(_)),
    must_contain(Code, "tail recursive accumulator pattern (Lua)"),
    must_contain(Code, "local function count_items"),
    halt(0).

goal_tree_java :-
    retractall(user:test_tree_fib(_, _)),
    assertz(user:(test_tree_fib(0, 0))),
    assertz(user:(test_tree_fib(1, 1))),
    assertz(user:(test_tree_fib(N, F) :-
                    N > 1,
                    N1 is N - 1,
                    N2 is N - 2,
                    test_tree_fib(N1, F1),
                    test_tree_fib(N2, F2),
                    F is F1 + F2)),
    use_module('src/unifyweaver/core/advanced/tree_recursion'),
    \+ module_property(java_target, file(_)),
    tree_recursion:can_compile_tree_recursion(test_tree_fib/2),
    tree_recursion:compile_tree_recursion(
        test_tree_fib/2, [target(java)], Code),
    module_property(java_target, file(_)),
    must_contain(Code, "Tree Recursion"),
    must_contain(Code, "public class "),
    halt(0).

goal_mutual_r :-
    retractall(user:is_even(_)),
    retractall(user:is_odd(_)),
    assertz(user:(is_even(0))),
    assertz(user:(is_even(N) :- N > 0, N1 is N - 1, is_odd(N1))),
    assertz(user:(is_odd(1))),
    assertz(user:(is_odd(N) :- N > 1, N1 is N - 1, is_even(N1))),
    use_module('src/unifyweaver/core/advanced/mutual_recursion'),
    \+ module_property(r_target, file(_)),
    mutual_recursion:compile_mutual_recursion(
        [is_even/1, is_odd/1], [target(r)], Code),
    module_property(r_target, file(_)),
    (   must_contain(Code, "is_even")
    ;   must_contain(Code, "function")
    ),
    halt(0).

goal_multicall_rust :-
    retractall(user:test_fib(_, _)),
    assertz(user:(test_fib(0, 0))),
    assertz(user:(test_fib(1, 1))),
    assertz(user:(test_fib(N, F) :-
                    N > 1,
                    N1 is N - 1,
                    N2 is N - 2,
                    test_fib(N1, F1),
                    test_fib(N2, F2),
                    F is F1 + F2)),
    use_module('src/unifyweaver/core/advanced/multicall_linear_recursion'),
    \+ module_property(rust_target, file(_)),
    multicall_linear_recursion:can_compile_multicall_linear(test_fib/2),
    multicall_linear_recursion:compile_multicall_linear_recursion(
        test_fib/2, [target(rust)], Code),
    module_property(rust_target, file(_)),
    must_contain(Code, "Multicall Linear Recursion"),
    must_contain(Code, "fn test_fib"),
    halt(0).

goal_direct_go :-
    retractall(user:test_dfib(_, _)),
    assertz(user:(test_dfib(0, 0))),
    assertz(user:(test_dfib(1, 1))),
    assertz(user:(test_dfib(N, F) :-
                    N > 1,
                    N1 is N - 1,
                    N2 is N - 2,
                    test_dfib(N1, F1),
                    test_dfib(N2, F2),
                    F is F1 + F2)),
    use_module('src/unifyweaver/core/advanced/direct_multi_call_recursion'),
    \+ module_property(go_target, file(_)),
    direct_multi_call_recursion:can_compile_direct_multi_call(test_dfib/2),
    direct_multi_call_recursion:compile_direct_multi_call(
        test_dfib/2, [target(go)], Code),
    module_property(go_target, file(_)),
    must_contain(Code, "Direct Multicall Recursion"),
    must_contain(Code, "package main"),
    halt(0).
