:- encoding(utf8).
% Helper goals invoked by fresh-process lazy-target tests.

:- module(lazy_target_subprocess_goals, [
    goal_broken_go/0,
    goal_retry_go/0,
    goal_extension_hooks/0,
    goal_hooks_order_go_awk/0,
    goal_hooks_order_awk_go/0,
    goal_compat_helper/0
]).

goal_broken_go :-
    consult('tests/core/lazy_target_fixtures'),
    use_module('src/unifyweaver/core/target_registry'),
    Broken = ':- module(go_target, []).\nbogus (((\n',
    lazy_target_fixtures:with_broken_target('go_target.pl', Broken, (
        catch(target_registry:ensure_target_available(go), E, true),
        nonvar(E),
        E = error(target_load_failed(go, _), _)
    )),
    halt(0).

goal_retry_go :-
    use_module('src/unifyweaver/core/compiler_driver'),
    assertz(user:person(alice)),
    target_registry:ensure_target_available(go),
    target_registry:verified_target_module(go_target),
    recursive_compiler:compile_recursive(person/1, [target(go)], Code),
    atom_string(Code, S),
    sub_string(S, _, _, _, "package "),
    halt(0).

goal_extension_hooks :-
    use_module('src/unifyweaver/core/target_registry'),
    use_module('src/unifyweaver/core/clause_body_analysis'),
    assertz((clause_body_analysis:render_guard_condition(lazy_ext_target, _, _, "true"))),
    \+ target_registry:target_module(lazy_ext_target, _),
    target_registry:ensure_target_for_hooks(lazy_ext_target),
    halt(0).

goal_hooks_order_go_awk :-
    use_module('src/unifyweaver/core/target_registry'),
    target_registry:ensure_target_available(go),
    target_registry:ensure_target_available(awk),
    (   clause(clause_body_analysis:render_guard_condition(go, _, _, _), _)
    ;   clause(clause_body_analysis:render_output_goal(go, _, _, _, _, _), _)
    ),
    (   clause(clause_body_analysis:render_guard_condition(awk, _, _, _), _)
    ;   clause(clause_body_analysis:render_output_goal(awk, _, _, _, _, _), _)
    ),
    halt(0).

goal_hooks_order_awk_go :-
    use_module('src/unifyweaver/core/target_registry'),
    target_registry:ensure_target_available(awk),
    target_registry:ensure_target_available(go),
    (   clause(clause_body_analysis:render_guard_condition(go, _, _, _), _)
    ;   clause(clause_body_analysis:render_output_goal(go, _, _, _, _, _), _)
    ),
    (   clause(clause_body_analysis:render_guard_condition(awk, _, _, _), _)
    ;   clause(clause_body_analysis:render_output_goal(awk, _, _, _, _, _), _)
    ),
    halt(0).

goal_compat_helper :-
    use_module('src/unifyweaver/core/recursive_compiler'),
    recursive_compiler:load_all_compiler_targets,
    assertz(user:person(alice)),
    recursive_compiler:compile_recursive(person/1, [target(bash)], B),
    atom_string(B, BS),
    sub_string(BS, _, _, _, "person"),
    recursive_compiler:compile_recursive(person/1, [target(go)], G),
    atom_string(G, GS),
    sub_string(GS, _, _, _, "package "),
    halt(0).
