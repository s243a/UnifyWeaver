:- encoding(utf8).
% Helper goals invoked by fresh-process lazy-target tests.

:- module(lazy_target_subprocess_goals, [
    goal_broken_go_syntax_twice/0,
    goal_broken_go_fail_directive_twice/0,
    goal_retry_go_fresh/0,
    goal_extension_compile_expression/0,
    goal_hooks_order_go_awk/0,
    goal_hooks_order_awk_go/0,
    goal_compat_helper_hooks/0,
    goal_missing_helper_go/0,
    goal_omitted_go_llvm_bash/0,
    goal_baseline_order_bash_go/0,
    goal_baseline_order_go_bash/0,
    goal_load_all_invoke_hooks/0
]).

:- use_module(library(plunit)).

setup_person :-
    retractall(user:person(_)),
    assertz(user:person(alice)).

catch_error(Goal, Error) :-
    catch(Goal, Error, true),
    nonvar(Error).

%% Same process: syntax-broken go with a valid-looking module header.
%% Both calls must reject (fail-closed; SWI may leave a partial module).
goal_broken_go_syntax_twice :-
    consult('tests/core/lazy_target_fixtures'),
    use_module('src/unifyweaver/core/target_registry',
               [ensure_target_available/1, verified_target_module/1,
                with_target_modules_dir/2]),
    Broken = ':- module(go_target, [compile_predicate/3]).\ncompile_predicate(_,_,_) :- true.\nbogus (((\n',
    lazy_target_fixtures:stage_unifyweaver_tree([], [break('go_target.pl', Broken)], Stage),
    atomic_list_concat([Stage, '/targets'], TD),
    setup_call_cleanup(
        true,
        with_target_modules_dir(TD, (
            catch_error(ensure_target_available(go), E1),
            E1 = error(target_load_failed(go, _), _),
            catch_error(ensure_target_available(go), E2),
            E2 = error(target_load_failed(go, _), _),
            \+ verified_target_module(go_target)
        )),
        lazy_target_fixtures:cleanup_stage(Stage)
    ),
    halt(0).

%% Same process: valid exports + failing directive (`:- fail.`).
%% SWI 9.0.4 may surface this as a warning; both calls must reject.
goal_broken_go_fail_directive_twice :-
    consult('tests/core/lazy_target_fixtures'),
    use_module('src/unifyweaver/core/target_registry',
               [ensure_target_available/1, verified_target_module/1,
                with_target_modules_dir/2]),
    Broken = ':- module(go_target, [compile_predicate/3]).\n:- fail.\ncompile_predicate(_,_,x).\n',
    lazy_target_fixtures:stage_unifyweaver_tree([], [break('go_target.pl', Broken)], Stage),
    atomic_list_concat([Stage, '/targets'], TD),
    setup_call_cleanup(
        true,
        with_target_modules_dir(TD, (
            catch_error(ensure_target_available(go), E1),
            E1 = error(target_load_failed(go, _), _),
            catch_error(ensure_target_available(go), E2),
            E2 = error(target_load_failed(go, _), _),
            \+ verified_target_module(go_target)
        )),
        lazy_target_fixtures:cleanup_stage(Stage)
    ),
    halt(0).

goal_retry_go_fresh :-
    consult('tests/core/lazy_target_fixtures'),
    use_module('src/unifyweaver/core/compiler_driver'),
    setup_person,
    target_registry:ensure_target_available(go),
    target_registry:verified_target_module(go_target),
    recursive_compiler:compile_recursive(person/1, [target(go)], Code),
    lazy_target_fixtures:code_matches_baseline(go, Code),
    halt(0).

%% Extension: unregistered target; compile_expression must use the hook.
goal_extension_compile_expression :-
    use_module('src/unifyweaver/core/target_registry'),
    use_module('src/unifyweaver/core/clause_body_analysis'),
    \+ target_registry:target_module(lazy_ext_target, _),
    assertz((clause_body_analysis:render_guard_condition(lazy_ext_target, _, _, "EXT_GUARD_OK"))),
    % Generic variable-head hook must NOT satisfy the extension contract:
    assertz((clause_body_analysis:render_output_goal(_, Goal, VM, "GENERIC", "_", VM) :-
                Goal = unexpected_never)),
    target_registry:ensure_target_for_hooks(lazy_ext_target),
    clause_body_analysis:build_head_varmap([X], 1, VM),
    clause_body_analysis:compile_expression(lazy_ext_target, (X > 0), VM, Code, Out, _),
    assertion(Code == "EXT_GUARD_OK"),
    assertion(Out == []),
    % Registered target still requires verified load even if a hook exists.
    assertz((clause_body_analysis:render_guard_condition(go, _, _, "SHOULD_NOT_BYPASS"))),
    consult('tests/core/lazy_target_fixtures'),
    use_module('src/unifyweaver/core/target_registry',
               [ensure_target_for_hooks/1, with_target_modules_dir/2]),
    lazy_target_fixtures:stage_unifyweaver_tree(['go_target.pl'], [], Stage),
    atomic_list_concat([Stage, '/targets'], TD),
    setup_call_cleanup(
        true,
        (   catch_error(with_target_modules_dir(TD, ensure_target_for_hooks(go)), EGo),
            assertion(EGo = error(target_unavailable(go), _))
        ),
        lazy_target_fixtures:cleanup_stage(Stage)
    ),
    halt(0).

invoke_go_awk_hooks(GoCode, AwkCode) :-
    use_module('src/unifyweaver/core/clause_body_analysis'),
    clause_body_analysis:build_head_varmap([X, Y], 1, VM),
    clause_body_analysis:compile_expression(
        go, (X > 0 -> Y = positive ; Y = negative), VM, GoCode, _, _),
    clause_body_analysis:compile_expression(
        awk, (X > 0 -> Y = positive ; Y = negative), VM, AwkCode, _, _).

assert_go_awk_distinct(GoCode, AwkCode) :-
    atom_string(GoCode, GS),
    atom_string(AwkCode, AS),
    assertion(sub_string(GS, _, _, _, "if arg1 > 0")),
    assertion(\+ sub_string(GS, _, _, _, "if (arg1 > 0)")),
    assertion(sub_string(AS, _, _, _, "if (arg1 > 0)")),
    assertion(GS \== AS).

goal_hooks_order_go_awk :-
    use_module('src/unifyweaver/core/target_registry'),
    target_registry:ensure_target_available(go),
    target_registry:ensure_target_available(awk),
    invoke_go_awk_hooks(Go, Awk),
    assert_go_awk_distinct(Go, Awk),
    halt(0).

goal_hooks_order_awk_go :-
    use_module('src/unifyweaver/core/target_registry'),
    target_registry:ensure_target_available(awk),
    target_registry:ensure_target_available(go),
    invoke_go_awk_hooks(Go, Awk),
    assert_go_awk_distinct(Go, Awk),
    halt(0).

goal_compat_helper_hooks :-
    consult('tests/core/lazy_target_fixtures'),
    use_module('src/unifyweaver/core/recursive_compiler'),
    recursive_compiler:load_all_compiler_targets,
    setup_person,
    recursive_compiler:compile_recursive(person/1, [target(bash)], B),
    lazy_target_fixtures:code_matches_baseline(bash, B),
    recursive_compiler:compile_recursive(person/1, [target(go)], G),
    lazy_target_fixtures:code_matches_baseline(go, G),
    invoke_go_awk_hooks(GoH, AwkH),
    assert_go_awk_distinct(GoH, AwkH),
    halt(0).

goal_load_all_invoke_hooks :-
    use_module('src/unifyweaver/core/target_registry'),
    target_registry:load_all_compiler_targets,
    invoke_go_awk_hooks(Go, Awk),
    assert_go_awk_distinct(Go, Awk),
    halt(0).

%% Missing transitive HELPER (go_runtime/custom_go) in a staged tree.
goal_missing_helper_go :-
    consult('tests/core/lazy_target_fixtures'),
    use_module('src/unifyweaver/core/target_registry',
               [ensure_target_available/1, with_target_modules_dir/2]),
    lazy_target_fixtures:stage_unifyweaver_tree(
        ['go_runtime/custom_go.pl'], [], Stage),
    atomic_list_concat([Stage, '/targets'], TD),
    setup_call_cleanup(
        true,
        with_target_modules_dir(TD, (
            catch_error(ensure_target_available(go), E),
            assertion(E = error(target_unavailable(go), _))
        )),
        lazy_target_fixtures:cleanup_stage(Stage)
    ),
    halt(0).

goal_omitted_go_llvm_bash :-
    consult('tests/core/lazy_target_fixtures'),
    use_module('src/unifyweaver/core/compiler_driver'),
    use_module('src/unifyweaver/core/target_registry',
               [with_target_modules_dir/2, verified_target_module/1]),
    setup_person,
    lazy_target_fixtures:stage_unifyweaver_tree(
        ['go_target.pl', 'llvm_target.pl'], [], Stage),
    atomic_list_concat([Stage, '/targets'], TD),
    setup_call_cleanup(
        true,
        with_target_modules_dir(TD, (
            catch_error(
                recursive_compiler:compile_recursive(person/1, [target(go)], _),
                EGo),
            assertion(EGo = error(target_unavailable(go), _)),
            catch_error(
                recursive_compiler:compile_recursive(person/1, [target(wat)], _),
                EWat),
            assertion(EWat = error(target_unavailable(wat), _)),
            once(recursive_compiler:compile_recursive(person/1, [target(bash)], Bash)),
            lazy_target_fixtures:code_matches_baseline(bash, Bash),
            \+ verified_target_module(go_target),
            \+ verified_target_module(llvm_target)
        )),
        lazy_target_fixtures:cleanup_stage(Stage)
    ),
    halt(0).

goal_baseline_order_bash_go :-
    consult('tests/core/lazy_target_fixtures'),
    use_module('src/unifyweaver/core/compiler_driver'),
    setup_person,
    once(recursive_compiler:compile_recursive(person/1, [target(bash)], B)),
    lazy_target_fixtures:code_matches_baseline(bash, B),
    once(recursive_compiler:compile_recursive(person/1, [target(go)], G)),
    lazy_target_fixtures:code_matches_baseline(go, G),
    once(recursive_compiler:compile_recursive(person/1, [target(csharp)], C)),
    lazy_target_fixtures:code_matches_baseline(csharp, C),
    once(recursive_compiler:compile_recursive(person/1, [target(wat)], W)),
    lazy_target_fixtures:code_matches_baseline(wat, W),
    halt(0).

goal_baseline_order_go_bash :-
    consult('tests/core/lazy_target_fixtures'),
    use_module('src/unifyweaver/core/compiler_driver'),
    setup_person,
    once(recursive_compiler:compile_recursive(person/1, [target(go)], G)),
    lazy_target_fixtures:code_matches_baseline(go, G),
    once(recursive_compiler:compile_recursive(person/1, [target(wat)], W)),
    lazy_target_fixtures:code_matches_baseline(wat, W),
    once(recursive_compiler:compile_recursive(person/1, [target(csharp)], C)),
    lazy_target_fixtures:code_matches_baseline(csharp, C),
    once(recursive_compiler:compile_recursive(person/1, [target(bash)], B)),
    lazy_target_fixtures:code_matches_baseline(bash, B),
    halt(0).
