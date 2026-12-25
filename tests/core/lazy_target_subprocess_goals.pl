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
    goal_missing_peer_helper_typr/0,
    goal_omitted_go_llvm_bash/0,
    goal_baseline_order_bash_go/0,
    goal_baseline_order_go_bash/0,
    goal_load_all_invoke_hooks/0,
    goal_shared_helper_poison_then_bash/0,
    goal_omit_does_not_poison/0,
    goal_silent_use_module_fail/0,
    goal_undeclared_helper_missing_at_load/0
]).

:- use_module(library(plunit)).
:- use_module(library(filesex)).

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
%% Missing HELPER of a PEER dependency (r's type_declarations via typr→r),
%% not a direct go_runtime helper.
goal_missing_peer_helper_typr :-
    consult('tests/core/lazy_target_fixtures'),
    use_module('src/unifyweaver/core/target_registry',
               [ensure_target_available/1, with_target_modules_dir/2,
                verified_target_module/1]),
    lazy_target_fixtures:stage_unifyweaver_tree(
        ['type_declarations.pl'], [], Stage),
    atomic_list_concat([Stage, '/targets'], TD),
    setup_call_cleanup(
        true,
        with_target_modules_dir(TD, (
            catch_error(ensure_target_available(typr), E),
            assertion(E = error(target_unavailable(typr), _)),
            % Omission must not poison: an unrelated intact target still loads.
            ensure_target_available(awk),
            assertion(verified_target_module(awk_target))
        )),
        lazy_target_fixtures:cleanup_stage(Stage)
    ),
    halt(0).

%% (a)+(b) Shared helper partially loads via lua; python then rejected
%% (process poison); bash still compiles.
goal_shared_helper_poison_then_bash :-
    consult('tests/core/lazy_target_fixtures'),
    use_module('src/unifyweaver/core/compiler_driver'),
    use_module('src/unifyweaver/core/target_registry',
               [ensure_target_available/1, with_target_modules_dir/2]),
    setup_person,
    BrokenHelper = ':- module(common_generator, [dummy_export/0]).\ndummy_export.\n:- fail.\n',
    lazy_target_fixtures:stage_unifyweaver_tree(
        [], [break('common_generator.pl', BrokenHelper)], Stage),
    atomic_list_concat([Stage, '/targets'], TD),
    setup_call_cleanup(
        true,
        with_target_modules_dir(TD, (
            catch_error(ensure_target_available(lua), ELua),
            assertion(ELua = error(target_load_failed(lua, _), _)),
            catch_error(ensure_target_available(python), EPy),
            assertion(EPy = error(target_load_failed(python, process_poisoned(_)), _)),
            once(recursive_compiler:compile_recursive(person/1, [target(bash)], Bash)),
            lazy_target_fixtures:code_matches_baseline(bash, Bash)
        )),
        lazy_target_fixtures:cleanup_stage(Stage)
    ),
    halt(0).

%% (c) Missing-file omission does not poison.
goal_omit_does_not_poison :-
    consult('tests/core/lazy_target_fixtures'),
    use_module('src/unifyweaver/core/target_registry',
               [ensure_target_available/1, with_target_modules_dir/2,
                verified_target_module/1]),
    lazy_target_fixtures:stage_unifyweaver_tree(['go_target.pl'], [], Stage),
    atomic_list_concat([Stage, '/targets'], TD),
    setup_call_cleanup(
        true,
        with_target_modules_dir(TD, (
            catch_error(ensure_target_available(go), EGo),
            assertion(EGo = error(target_unavailable(go), _)),
            ensure_target_available(awk),
            assertion(verified_target_module(awk_target)),
            \+ target_registry:target_load_process_poison(_)
        )),
        lazy_target_fixtures:cleanup_stage(Stage)
    ),
    halt(0).

%% Undeclared helper missing at load time (bypasses preflight) → poison;
%% Bash still matches baseline.
goal_undeclared_helper_missing_at_load :-
    consult('tests/core/lazy_target_fixtures'),
    use_module('src/unifyweaver/core/compiler_driver'),
    use_module('src/unifyweaver/core/target_registry',
               [ensure_target_available/1, with_target_modules_dir/2]),
    setup_person,
    lazy_target_fixtures:stage_unifyweaver_tree([], [], Stage),
    atomic_list_concat([Stage, '/targets'], TD),
    atomic_list_concat([TD, '/awk_target.pl'], AwkPath),
    setup_call_cleanup(
        open(AwkPath, append, AS),
        write(AS, '\n:- use_module(\'lazy_undeclared_helper\').\n'),
        close(AS)
    ),
    % Helper file intentionally absent — not in target_module_nested_depends.
    setup_call_cleanup(
        true,
        with_target_modules_dir(TD, (
            catch_error(ensure_target_available(awk), EAwk),
            assertion(EAwk = error(target_load_failed(awk, missing_dependency(_)), _)),
            catch_error(ensure_target_available(python), EPy),
            assertion(EPy = error(target_load_failed(python, process_poisoned(_)), _)),
            once(recursive_compiler:compile_recursive(person/1, [target(bash)], Bash)),
            lazy_target_fixtures:code_matches_baseline(bash, Bash)
        )),
        lazy_target_fixtures:cleanup_stage(Stage)
    ),
    halt(0).

%% (e) Failed use_module with no captured diagnostic is rejected (+ poisons).
goal_silent_use_module_fail :-
    consult('tests/core/lazy_target_fixtures'),
    use_module('src/unifyweaver/core/target_registry',
               [ensure_target_available/1, with_target_modules_dir/2,
                verified_target_module/1,
                test_only_force_silent_use_module_failure/0]),
    lazy_target_fixtures:stage_unifyweaver_tree([], [], Stage),
    atomic_list_concat([Stage, '/targets'], TD),
    setup_call_cleanup(
        assertz(target_registry:test_only_force_silent_use_module_failure),
        with_target_modules_dir(TD, (
            catch_error(ensure_target_available(go), E1),
            assertion(E1 = error(target_load_failed(go, use_module_failed_without_diagnostic), _)),
            \+ verified_target_module(go_target),
            catch_error(ensure_target_available(awk), E2),
            assertion(E2 = error(target_load_failed(awk, process_poisoned(_)), _))
        )),
        (   retractall(target_registry:test_only_force_silent_use_module_failure),
            lazy_target_fixtures:cleanup_stage(Stage)
        )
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
