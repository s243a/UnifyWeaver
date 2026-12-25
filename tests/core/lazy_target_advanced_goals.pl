:- encoding(utf8).
% Fresh-process goals for advanced entry-point lazy-load pins.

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

setup_factorial :-
    retractall(user:factorial(_, _)),
    assertz(user:(factorial(0, 1))),
    assertz(user:(factorial(N, F) :- N > 0, N1 is N - 1, factorial(N1, F1), F is N * F1)).

goal_advanced_recursive_go :-
    setup_factorial,
    use_module('src/unifyweaver/core/advanced/advanced_recursive_compiler'),
    \+ module_property(go_target, file(_)),
    advanced_recursive_compiler:compile_advanced_recursive(factorial/2, [target(go)], Code),
    module_property(go_target, file(_)),
    atom_string(Code, S),
    (   sub_string(S, _, _, _, "package ")
    ;   sub_string(S, _, _, _, "func ")
    ;   sub_string(S, _, _, _, "factorial")
    ),
    halt(0).

goal_predicate_group_go :-
    setup_factorial,
    use_module('src/unifyweaver/core/advanced/advanced_recursive_compiler'),
    \+ module_property(go_target, file(_)),
    advanced_recursive_compiler:compile_predicate_group([factorial/2], [target(go)], Code),
    module_property(go_target, file(_)),
    atom_string(Code, S),
    S \= "",
    halt(0).

goal_linear_python :-
    setup_factorial,
    use_module('src/unifyweaver/core/advanced/linear_recursion'),
    \+ module_property(python_target, file(_)),
    linear_recursion:compile_linear_recursion(factorial/2, [target(python)], Code),
    module_property(python_target, file(_)),
    atom_string(Code, S),
    (sub_string(S, _, _, _, "def ") ; sub_string(S, _, _, _, "factorial")),
    halt(0).

goal_tail_lua :-
    retractall(user:count_items(_, _, _)),
    assertz(user:(count_items([], Acc, Acc))),
    assertz(user:(count_items([_|T], Acc, N) :- Acc1 is Acc + 1, count_items(T, Acc1, N))),
    use_module('src/unifyweaver/core/advanced/tail_recursion'),
    \+ module_property(lua_target, file(_)),
    (   tail_recursion:can_compile_tail_recursion(count_items/3)
    ->  tail_recursion:compile_tail_recursion(count_items/3, [target(lua)], Code),
        module_property(lua_target, file(_)),
        atom_string(Code, S),
        S \= ""
    ;   use_module('src/unifyweaver/core/target_registry'),
        target_registry:ensure_target_for_hooks(lua),
        module_property(lua_target, file(_))
    ),
    halt(0).

goal_tree_java :-
    retractall(user:tree_sum(_, _)),
    assertz(user:(tree_sum(empty, 0))),
    assertz(user:(tree_sum(node(V,L,R), S) :-
                    tree_sum(L, SL), tree_sum(R, SR), S is V + SL + SR)),
    use_module('src/unifyweaver/core/advanced/tree_recursion'),
    \+ module_property(java_target, file(_)),
    (   tree_recursion:can_compile_tree_recursion(tree_sum/2)
    ->  tree_recursion:compile_tree_recursion(tree_sum/2, [target(java)], Code),
        module_property(java_target, file(_)),
        atom_string(Code, S),
        S \= ""
    ;   use_module('src/unifyweaver/core/target_registry'),
        target_registry:ensure_target_for_hooks(java),
        module_property(java_target, file(_))
    ),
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
    mutual_recursion:compile_mutual_recursion([is_even/1, is_odd/1], [target(r)], Code),
    module_property(r_target, file(_)),
    atom_string(Code, S),
    S \= "",
    halt(0).

goal_multicall_rust :-
    retractall(user:fib(_, _)),
    assertz(user:(fib(0, 0))),
    assertz(user:(fib(1, 1))),
    assertz(user:(fib(N, F) :- N > 1, N1 is N - 1, N2 is N - 2,
                              fib(N1, F1), fib(N2, F2), F is F1 + F2)),
    use_module('src/unifyweaver/core/advanced/multicall_linear_recursion'),
    \+ module_property(rust_target, file(_)),
    (   multicall_linear_recursion:can_compile_multicall_linear(fib/2)
    ->  multicall_linear_recursion:compile_multicall_linear_recursion(fib/2, [target(rust)], Code),
        module_property(rust_target, file(_)),
        atom_string(Code, S),
        S \= ""
    ;   use_module('src/unifyweaver/core/target_registry'),
        target_registry:ensure_target_for_hooks(rust),
        module_property(rust_target, file(_))
    ),
    halt(0).

goal_direct_go :-
    retractall(user:fib(_, _)),
    assertz(user:(fib(0, 0))),
    assertz(user:(fib(1, 1))),
    assertz(user:(fib(N, F) :- N > 1, N1 is N - 1, N2 is N - 2,
                              fib(N1, F1), fib(N2, F2), F is F1 + F2)),
    use_module('src/unifyweaver/core/advanced/direct_multi_call_recursion'),
    \+ module_property(go_target, file(_)),
    (   direct_multi_call_recursion:can_compile_direct_multi_call(fib/2)
    ->  direct_multi_call_recursion:compile_direct_multi_call(fib/2, [target(go)], Code),
        module_property(go_target, file(_)),
        atom_string(Code, S),
        S \= ""
    ;   use_module('src/unifyweaver/core/target_registry'),
        target_registry:ensure_target_for_hooks(go),
        module_property(go_target, file(_))
    ),
    halt(0).
