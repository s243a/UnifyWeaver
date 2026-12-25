/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2025 John William Creighton (s243a)
 *
 * Target Registry - Central registry for UnifyWeaver compilation targets
 *
 * This module manages metadata about available targets, their runtime families,
 * and capabilities. It enables cross-target glue to determine how targets
 * should communicate.
 */

:- module(target_registry, [
    % Target registration
    register_target/3,          % register_target(Name, Family, Capabilities)
    unregister_target/1,        % unregister_target(Name)

    % Target queries
    target_exists/1,            % target_exists(Name)
    target_family/2,            % target_family(Target, Family)
    target_capabilities/2,      % target_capabilities(Target, Capabilities)
    targets_same_family/2,      % targets_same_family(Target1, Target2)

    % Family queries
    family_targets/2,           % family_targets(Family, Targets)

    % Listing
    list_targets/1,             % list_targets(Targets)
    list_families/1,            % list_families(Families)

    % Location defaults
    default_location/2,         % default_location(Target, Location)
    default_transport/3,        % default_transport(Location1, Location2, Transport)

    % Target module linking
    target_module/2,            % target_module(Target, Module)
    compile_to_target/4,        % compile_to_target(Target, Pred/Arity, Options, Code)
    ensure_target_available/1,  % ensure_target_available(+Target)
    ensure_target_for_hooks/1,  % ensure_target_for_hooks(+Target) — extension-aware
    ensure_target_module_available/2, % ensure_target_module_available(+Target, +Module)
    load_all_compiler_targets/0, % compatibility: eagerly load former recursive_compiler imports
    target_modules_directory/1, % +Dir used to resolve ../targets
    with_target_modules_dir/2,  % TEST-ONLY: with_target_modules_dir(+Dir, :Goal)
    verified_target_module/1,   % verified_target_module(?Module) — current source identity
    failed_target_module/1,     % failed_target_module(?Module) — fail-closed record
    test_only_force_silent_use_module_failure/0, % TEST-ONLY dynamic flag

    % Capability queries
    target_has_capability/2,    % target_has_capability(Target, Capability)
    targets_with_capability/2   % targets_with_capability(Capability, Targets)
]).

:- use_module(library(lists)).
:- use_module(library(thread)).
:- use_module(target_load_deps, [
    target_module_depends/2,
    target_module_nested_depends/2,
    compiler_target_modules/1,
    target_module_closure/2,
    target_module_closure_set/2
]).
:- meta_predicate with_target_modules_dir(+, 0).

%% ============================================
%% Dynamic storage for targets
%% ============================================

:- dynamic registered_target/3.  % registered_target(Name, Family, Capabilities)

%% ============================================
%% Target Registration
%% ============================================

%% register_target(+Name, +Family, +Capabilities)
%  Register a new target with its runtime family and capabilities.
%  Capabilities is a list of atoms describing what the target supports.
%
%  Example:
%    register_target(python, python, [streaming, pipes, libraries, ml])
%
register_target(Name, Family, Capabilities) :-
    atom(Name),
    atom(Family),
    is_list(Capabilities),
    (   registered_target(Name, _, _)
    ->  retract(registered_target(Name, _, _))
    ;   true
    ),
    assertz(registered_target(Name, Family, Capabilities)).

%% unregister_target(+Name)
%  Remove a target from the registry.
%
unregister_target(Name) :-
    retractall(registered_target(Name, _, _)).

%% ============================================
%% Target Queries
%% ============================================

%% target_exists(+Name)
%  True if a target with the given name is registered.
%
target_exists(Name) :-
    registered_target(Name, _, _).

%% target_family(?Target, ?Family)
%  Query or check the runtime family of a target.
%
target_family(Target, Family) :-
    registered_target(Target, Family, _).

%% target_capabilities(?Target, ?Capabilities)
%  Query the capabilities list of a target.
%
target_capabilities(Target, Capabilities) :-
    registered_target(Target, _, Capabilities).

%% targets_same_family(+Target1, +Target2)
%  True if both targets belong to the same runtime family.
%  Targets in the same family can communicate in-process.
%
targets_same_family(Target1, Target2) :-
    target_family(Target1, Family),
    target_family(Target2, Family).

%% ============================================
%% Family Queries
%% ============================================

%% family_targets(+Family, -Targets)
%  Get all targets belonging to a runtime family.
%
family_targets(Family, Targets) :-
    findall(T, target_family(T, Family), Targets).

%% ============================================
%% Listing
%% ============================================

%% list_targets(-Targets)
%  Get a list of all registered target names.
%
list_targets(Targets) :-
    findall(Name, registered_target(Name, _, _), Targets).

%% list_families(-Families)
%  Get a list of all unique runtime families.
%
list_families(Families) :-
    findall(F, registered_target(_, F, _), AllFamilies),
    sort(AllFamilies, Families).

%% ============================================
%% Location and Transport Defaults
%% ============================================

%% default_location(+Target, -Location)
%  Get the default location type for a target.
%  Most targets default to local_process.
%
default_location(Target, in_process) :-
    target_family(Target, Family),
    in_process_family(Family),
    !.
default_location(_, local_process).

%% in_process_family(+Family)
%  Families that support in-process communication.
%
in_process_family(dotnet).
in_process_family(jvm).

%% default_transport(+Location1, +Location2, -Transport)
%  Get the default transport for communicating between two locations.
%
default_transport(in_process, in_process, direct) :- !.
default_transport(local_process, local_process, pipe) :- !.
default_transport(local_process, remote(_), http) :- !.
default_transport(remote(_), local_process, http) :- !.
default_transport(remote(_), remote(_), http) :- !.
default_transport(_, _, pipe).  % Fallback

%% ============================================
%% Built-in Target Definitions
%% ============================================

%% Initialize built-in targets on module load
register_builtin_targets :-
    % Shell family - always separate processes, pipe communication
    register_target(bash, shell, [streaming, pipes, process_control, scripting]),
    register_target(awk, shell, [streaming, pipes, regex, aggregation, text_processing]),
    register_target(perl, shell, [streaming, pipes, regex, scripting, text_processing]),

    % R family
    register_target(r, r, [streaming, pipes, data_science, statistical, vectorization]),
    register_target(typr, r, [streaming, pipes, data_science, statistical, vectorization, types, gradual_typing]),

    % Python family
    register_target(python, python, [streaming, pipes, libraries, ml, data_science]),
    register_target(wam_python, python, [compiled, streaming, wam, trail_backtracking, ml_interop, foreign_predicates]),
    register_target(ironpython, dotnet, [streaming, dotnet_interop, scripting]),

    % Ruby family
    register_target(ruby, ruby, [streaming, blocks, metaprogramming, gems, scripting]),

    % Lua family
    register_target(lua, lua, [scripting, fast, embedded, tables, coroutines]),
    register_target(wam_lua, lua, [compiled, scripting, embedded, wam, choice_points, hybrid, tables]),

    % .NET family - can share process
    register_target(csharp, dotnet, [compiled, streaming, linq, async]),
    register_target(csharp_native, dotnet, [compiled, streaming, linq, procedural, recursion]),
    register_target(fsharp, dotnet, [compiled, streaming, functional, linq]),
    register_target(wam_fsharp, dotnet, [compiled, streaming, functional, linq, wam, pattern_matching, choice_points]),
    register_target(powershell, dotnet, [scripting, streaming, system_admin, dotnet_interop]),

    % JVM family - can share process
    register_target(java, jvm, [compiled, streaming, enterprise]),
    register_target(scala, jvm, [compiled, streaming, functional]),
    register_target(clojure, jvm, [compiled, streaming, functional, lisp]),
    register_target(wam_clojure, jvm, [compiled, streaming, functional, lisp, wam, choice_points, hybrid]),
    register_target(jython, jvm, [scripting, jvm_interop]),
    register_target(kotlin, jvm, [compiled, streaming, android, coroutines]),
    register_target(wam_kotlin, jvm, [compiled, streaming, wam, hybrid, choice_points, coroutines]),
    register_target(jamaica, jvm, [assembly, bytecode, macros, native_lowering, recursion, bindings, components]),
    register_target(krakatau, jvm, [assembly, bytecode, roundtrip, native_lowering, recursion, bindings, components]),

    % Native family - compiled binaries
    register_target(go, native, [compiled, streaming, concurrency, cross_platform]),
    register_target(rust, native, [compiled, streaming, memory_safe, performance]),
    register_target(c, native, [compiled, performance, low_level]),
    register_target(wam_c, native, [compiled, performance, low_level, wam, manual_memory]),
    register_target(wam_cpp, native, [compiled, performance, low_level, wam, hybrid, manual_memory, choice_points]),

    % JavaScript family - runtime selection via js_runtime_choice/2
    register_target(typescript, javascript, [types, async, modules, generics]),
    register_target(annotated_js, javascript, [jsdoc, tsc_checked, modules, async]),
    register_target(vanilla_js, javascript, [plain, modules, async]),
    register_target(clojurescript, javascript, [streaming, functional, lisp, browser, scittle, nbb, babashka, interpreted]),
    register_target(node, javascript, [streaming, npm, filesystem, async]),
    register_target(deno, javascript, [typescript, permissions, secure, async]),
    register_target(bun, javascript, [fast, npm_compat, bundled, async]),
    register_target(browser, javascript, [dom, async, web_apis, fetch]),
    register_target(wam_javascript, javascript, [wam, choice_points, hybrid]),

    % Functional family
    register_target(haskell, functional, [compiled, types, lazy, pattern_matching]),

    % Rattle (Rust dialect; research preview, see docs/RATTLE_TARGET.md)
    register_target(rattle, native, [compiled, types, rust_dialect]),

    % BEAM family
    register_target(elixir, beam, [compiled, streaming, functional, actors, pattern_matching]),

    % Low-level family
    register_target(llvm, lowlevel, [compiled, native, optimization]),
    register_target(wasm, lowlevel, [browser, sandboxed, portable]),
    register_target(wat, lowlevel, [browser, sandboxed, portable, structured_control_flow, native_lowering]),

    % Database
    register_target(sql, database, [queries, transactions, relational]),

    % Circuit family - WAM lowered to a fixed-size FP32 circuit (Circuit IR).
    % See docs/proposals/WAM_CIRCUIT_IR_PROPOSAL.md.
    register_target(wam_circuit, circuit, [wam, circuit, fixed_size_state, exact_reference_evaluator]).

:- register_builtin_targets.

%% ============================================
%% Target Module Linking
%% ============================================

:- dynamic target_module/2.  % target_module(Name, Module)

target_module(go, go_target).
target_module(rust, rust_target).
target_module(c, c_target).
target_module(wam_c, wam_c_target).
target_module(wam_cpp, wam_cpp_target).
target_module(csharp, csharp_target).
target_module(csharp_native, csharp_native_target).
% csharp_query_target is a plan-API shim (no compile_predicate/3); do not
% register it for compile_to_target/4. Use target(csharp) / csharp_target.
target_module(fsharp, fsharp_target).
target_module(powershell, powershell_target).
target_module(java, java_target).
target_module(scala, scala_target).
target_module(kotlin, kotlin_target).
target_module(wam_kotlin, wam_kotlin_target).
target_module(clojure, clojure_target).
target_module(clojurescript, clojurescript_target).
target_module(wam_clojure, wam_clojure_target).
target_module(jython, jython_target).
target_module(jamaica, jamaica_target).
target_module(krakatau, krakatau_target).
target_module(bash, bash_target).
target_module(awk, awk_target).
target_module(perl, perl_target).
target_module(python, python_target).
target_module(wam_python, wam_python_target).
target_module(r, r_target).
target_module(typr, typr_target).
target_module(ruby, ruby_target).
target_module(lua, lua_target).
target_module(wam_lua, wam_lua_target).
target_module(typescript, typescript_target).
target_module(annotated_js, annotated_js_target).
target_module(vanilla_js, vanilla_js_target).
target_module(wam_javascript, wam_javascript_target).
target_module(haskell, haskell_target).
target_module(rattle, rattle_target).
target_module(elixir, elixir_target).
target_module(wam_fsharp, wam_fsharp_target).
target_module(llvm, llvm_target).
target_module(wat, wat_target).
target_module(sql, sql_target).
target_module(cpp, cpp_target).
target_module(vbnet, vbnet_target).
target_module(ilasm, ilasm_target).
target_module(wam_circuit, wam_circuit_target).

%% Directory of this file, recorded at load time, so target modules can be
%% found next to it in ../targets/.
%%
%% Process / installation assumptions (lazy target loading):
%%   - The on-disk target installation is immutable for the lifetime of a
%%     process. Do not hot-patch target files and expect recovery in-process.
%%   - An already-loaded external module (e.g. brought in by a prior consult
%%     or another library) is NOT certified as a fresh clean load from the
%%     registry path; verification requires a clean use_module of that path
%%     with matching module_property(file(_)) identity.
%%   - After ANY failed load of an *installed* target (errors, failed
%%     directive/warnings, use_module failing with no diagnostic, or a
%%     missing dependency discovered *during* load — including undeclared/
%%     nested/dynamic use_module paths not covered by preflight), the
%%     process is *poisoned*: further non-Bash target loads raise
%%     target_load_failed(T, process_poisoned(FirstFailure)). Start a fresh
%%     process. Bash compilation is unaffected.
%%   - Only a missing file caught by PREFLIGHT (before any use_module starts)
%%     stays a non-poisoning target_unavailable. During-load
%%     existence_error/source_sink / missing_source diagnostics are
%%     target_load_failed(T, missing_dependency(File)) and DO poison.
%%   - Dynamic/computed load paths remain documented exceptions
%%     (target_load_deps:target_module_dynamic_load_exceptions/1); they are
%%     not fully enumerated by the static audit.
:- dynamic registry_source_dir/1.
:- dynamic target_modules_dir_override/1.
% verified_target_source(Module, AbsPath, Mtime) — success cache keyed by identity
:- dynamic verified_target_source/3.
% failed_target_source(Module, AbsPath, Reason) — fail-closed; never auto-clears
:- dynamic failed_target_source/3.
% target_load_process_poison(FirstFailure) — process-wide fail-closed gate
:- dynamic target_load_process_poison/1.
% TEST-ONLY: when asserted, skip use_module and treat load as silent failure.
:- dynamic test_only_force_silent_use_module_failure/0.
% Thread-local load diagnostics (no cross-thread races on the issue list).
:- thread_local captured_load_issue/1.

:- prolog_load_context(directory, Dir),
   retractall(registry_source_dir(_)),
   assertz(registry_source_dir(Dir)).

%% Public views over the identity-keyed caches.
verified_target_module(Module) :-
    nonvar(Module),
    !,
    module_source_identity(Module, Path, Mtime),
    verified_target_source(Module, Path, Mtime).
verified_target_module(Module) :-
    verified_target_source(Module, Path, Mtime),
    module_source_identity(Module, Path, Mtime).

failed_target_module(Module) :-
    nonvar(Module),
    !,
    module_source_identity(Module, Path, _),
    failed_target_source(Module, Path, _).
failed_target_module(Module) :-
    failed_target_source(Module, _, _).

%% target_modules_directory(-Dir)
%  Directory containing *_target.pl modules.
target_modules_directory(Dir) :-
    target_modules_dir_override(Dir), !.
target_modules_directory(Dir) :-
    registry_source_dir(CoreDir),
    atomic_list_concat([CoreDir, '/../targets'], Dir).

%% with_target_modules_dir(+Dir, :Goal)
%  TEST-ONLY helper. Directory overrides must not be used to silently reuse a
%  verified cache from another tree: the success cache is keyed by absolute
%  path + mtime. Prefer a fresh process when loading from a staged tree so
%  relative ../core imports cannot resolve into the live checkout.
with_target_modules_dir(Dir, Goal) :-
    setup_call_cleanup(
        (   retractall(target_modules_dir_override(_)),
            assertz(target_modules_dir_override(Dir))
        ),
        Goal,
        retractall(target_modules_dir_override(_))
    ).

%% ensure_target_module_loaded(+Module)
%  Soft load for callers that tolerate a missing module (legacy). Prefer
%  ensure_target_available/1 or ensure_target_module_available/2.
ensure_target_module_loaded(Module) :-
    (   verified_target_module(Module)
    ->  true
    ;   module_to_target_name(Module, Target),
        catch(ensure_target_module_available(Target, Module), _, true)
    ).

%% ============================================
%% Extension contract (hooks without registry)
%% ============================================
%
% Registered targets (target_module/2) ALWAYS go through the verified loader.
% A broken registered target that managed to install one multifile clause must
% NOT bypass verification.
%
% An *unregistered* target name is usable through compile_expression/6 and the
% advanced multifile pattern hooks only when a *specific* custom hook clause
% exists whose first argument is ground and identical to that target atom
% (not a variable/generic head that would unify with any name).
%
% ensure_target_for_hooks/1:
%   1. bash — always ok
%   2. registered target → ensure_target_available/1 (verified load)
%   3. unregistered + specific applicable custom hook → ok
%   4. otherwise → target_unavailable

%% ensure_target_for_hooks(+Target)
ensure_target_for_hooks(bash) :- !.
ensure_target_for_hooks(Target) :-
    target_module(Target, _),
    !,
    ensure_target_available(Target).
ensure_target_for_hooks(Target) :-
    specific_custom_extension_hook(Target),
    !.
ensure_target_for_hooks(Target) :-
    report_target_unavailable(Target).

%% specific_custom_extension_hook(+Target)
%  True iff a known multifile hook has a clause whose Target argument is
%  ground and == Target (rejects variable/generic heads).
specific_custom_extension_hook(Target) :-
    atom(Target),
    (   specific_hook_clause(clause_body_analysis:render_guard_condition/4, Target)
    ;   specific_hook_clause(clause_body_analysis:render_output_goal/6, Target)
    ;   specific_hook_clause(clause_body_analysis:render_branch_value/4, Target)
    ;   specific_hook_clause(clause_body_analysis:render_ite_block/7, Target)
    ;   specific_hook_clause(tail_recursion:compile_tail_pattern/9, Target)
    ;   specific_hook_clause(linear_recursion:compile_linear_pattern/8, Target)
    ;   specific_hook_clause(tree_recursion:compile_tree_pattern/6, Target)
    ;   specific_hook_clause(mutual_recursion:compile_mutual_pattern/5, Target)
    ;   specific_hook_clause(multicall_linear_recursion:compile_multicall_pattern/6, Target)
    ;   specific_hook_clause(direct_multi_call_recursion:compile_direct_multicall_pattern/5, Target)
    ;   specific_hook_clause(advanced_recursive_compiler:compile_general_recursive_pattern/6, Target)
    ),
    !.

%% specific_hook_clause(+Module:Name/Arity, +Target)
specific_hook_clause(Mod:Name/Arity, Target) :-
    current_predicate(Mod:Name/Arity),
    functor(Head, Name, Arity),
    arg(1, Head, Target),
    clause(Mod:Head, _Body, Ref),
    clause(Mod:HeadExact, _, Ref),
    arg(1, HeadExact, T0),
    T0 == Target.

%% ensure_target_available(+Target)
%  Load the Prolog module for Target on demand. Succeeds for bash without
%  loading a target module. Missing files → target_unavailable(Target)
%  (does NOT poison the process). Broken installs → target_load_failed and
%  poison further non-Bash loads in this process.
ensure_target_available(bash) :- !.
ensure_target_available(Target) :-
    reject_if_process_poisoned(Target),
    (   target_module(Target, Module)
    ->  ensure_target_module_available(Target, Module)
    ;   report_target_unavailable(Target)
    ).

%% ensure_target_module_available(+Target, +Module)
ensure_target_module_available(Target, Module) :-
    with_mutex(unifyweaver_target_load,
               ensure_target_module_available_locked(Target, Module)).

ensure_target_module_available_locked(Target, Module) :-
    reject_if_process_poisoned(Target),
    module_expected_base(Module, Base),
    absolute_file_name(Base, AbsPath,
                       [file_type(prolog), access(read), file_errors(fail)]),
    !,
    time_file(AbsPath, Mtime),
    (   failed_target_source(Module, AbsPath, Reason)
    ->  % Prior installed-target failure: keep fail-closed + poison if needed.
        poison_target_load_process(target_load_failed(Target, previously_failed(Reason))),
        report_target_load_failed(Target, previously_failed(Reason))
    ;   verified_target_source(Module, AbsPath, Mtime)
    ->  true
    ;   ensure_closure_sources_and_helpers(Target, Module),
        load_closure_verified(Target, Module)
    ).
ensure_target_module_available_locked(Target, Module) :-
    % Missing root file (or unreadable) — preflight omission; do NOT poison.
    record_failed_missing(Module),
    report_target_unavailable(Target).

%% module_expected_base(+Module, -BaseNoExt)
module_expected_base(Module, Base) :-
    target_modules_directory(Dir),
    atomic_list_concat([Dir, '/', Module], Base).

%% module_source_identity(+Module, -AbsPath, -Mtime)
module_source_identity(Module, AbsPath, Mtime) :-
    module_expected_base(Module, Base),
    absolute_file_name(Base, AbsPath,
                       [file_type(prolog), access(read), file_errors(fail)]),
    time_file(AbsPath, Mtime).

%% ensure_closure_sources_and_helpers(+Target, +Module)
%  Peer *_target.pl files and nested helpers for EVERY closure member.
%  Missing files are preflight omissions → target_unavailable (no poison).
ensure_closure_sources_and_helpers(Target, Module) :-
    target_module_closure_set(Module, Deps),
    target_modules_directory(Dir),
    (   member(Dep, Deps),
        atomic_list_concat([Dir, '/', Dep], Base),
        \+ exists_source(Base)
    ->  report_target_unavailable(Target)
    ;   true
    ),
    (   member(Dep, Deps),
        nested_helper_missing(Dep, Dir)
    ->  report_target_unavailable(Target)
    ;   true
    ).

nested_helper_missing(Module, Dir) :-
    target_module_nested_depends(Module, RelPaths),
    member(Rel, RelPaths),
    atomic_list_concat([Dir, '/', Rel], Path),
    atom_concat(Path, '.pl', PathPl),
    \+ (exists_source(Path) ; exists_file(Path) ; exists_file(PathPl)).

%% load_closure_verified(+Target, +RootModule)
%  Load peer deps before Root in dependency order; each module is verified
%  individually. Never certify a module from module_property(file(_)) alone.
load_closure_verified(Target, RootModule) :-
    target_module_closure_set(RootModule, All),
    topological_target_modules(All, Order),
    maplist(load_one_module_verified(Target), Order).

%% topological_target_modules(+Modules, -Order)
%  Kahn-style order: a module appears after every peer it depends on.
topological_target_modules(Modules, Order) :-
    sort(Modules, Ms),
    topological_target_modules_(Ms, [], Order).

topological_target_modules_([], Acc, Order) :-
    reverse(Acc, Order).
topological_target_modules_(Remaining, Acc, Order) :-
    select(M, Remaining, Rest),
    \+ (target_module_depends(M, Deps),
        member(D, Deps),
        memberchk(D, Remaining)),
    !,
    topological_target_modules_(Rest, [M|Acc], Order).
topological_target_modules_(Remaining, Acc, Order) :-
    % Cycle or missing edge declaration: fall back to Remaining ++ Acc order.
    append(Acc, Remaining, Order0),
    reverse(Order0, Order).

load_one_module_verified(Target, Module) :-
    reject_if_process_poisoned(Target),
    module_expected_base(Module, Base),
    (   absolute_file_name(Base, AbsPath,
                           [file_type(prolog), access(read), file_errors(fail)])
    ->  time_file(AbsPath, Mtime),
        (   failed_target_source(Module, AbsPath, Reason)
        ->  poison_target_load_process(
                target_load_failed(Target, previously_failed(Reason))),
            report_target_load_failed(Target, previously_failed(Reason))
        ;   verified_target_source(Module, AbsPath, Mtime)
        ->  true
        ;   load_target_module_verified(Target, Module, Base, AbsPath, Mtime)
        )
    ;   report_target_unavailable(Target)
    ).

%% load_target_module_verified(+Target, +Module, +Base, +AbsPath, +Mtime)
load_target_module_verified(Target, Module, Base, AbsPath, Mtime) :-
    setup_call_cleanup(
        asserta((user:message_hook(Term, Kind, Lines) :-
                    capture_target_load_message(Term, Kind, Lines),
                    fail), HookRef),
        (   retractall(captured_load_issue(_)),
            (   test_only_force_silent_use_module_failure
            ->  LoadOk = false
            ;   catch(use_module(Base, []), Error,
                      (   assertz(captured_load_issue(exception(Error))),
                          fail
                      ))
            ->  LoadOk = true
            ;   LoadOk = false
            ),
            findall(I, captured_load_issue(I), Issues),
            decide_verified_load(Target, Module, AbsPath, Mtime, LoadOk, Issues)
        ),
        erase(HookRef)
    ).

%% decide_verified_load(+Target, +Module, +AbsPath, +Mtime, +LoadOk, +Issues)
decide_verified_load(Target, Module, AbsPath, Mtime, true, []) :-
    !,
    (   target_module_appears_sound(Module, AbsPath)
    ->  retractall(verified_target_source(Module, AbsPath, _)),
        assertz(verified_target_source(Module, AbsPath, Mtime))
    ;   fail_installed_target_load(Target, Module, AbsPath, unsound_after_load)
    ).
decide_verified_load(Target, Module, AbsPath, _Mtime, false, []) :-
    !,
    % use_module failed with no captured diagnostic — still a failure.
    fail_installed_target_load(Target, Module, AbsPath,
                               use_module_failed_without_diagnostic).
decide_verified_load(Target, Module, AbsPath, _Mtime, _LoadOk, Issues) :-
    (   during_load_missing_dependency(Issues, File)
    ->  % Discovered mid-load (undeclared/dynamic/nested path, or file
        % removed between preflight and use_module). Fail closed + poison.
        fail_installed_target_load(Target, Module, AbsPath,
                                   missing_dependency(File))
    ;   fail_installed_target_load(Target, Module, AbsPath, Issues)
    ).

%% during_load_missing_dependency(+Issues, -File)
during_load_missing_dependency(Issues, File) :-
    member(missing_source(File), Issues), !.
during_load_missing_dependency(Issues, File) :-
    member(exception(error(existence_error(source_sink, File), _)), Issues), !.

%% target_module_appears_sound(+Module, +AbsPath)
%  After a clean load, require the module's loaded file identity matches the
%  path we just asked to load (rejects already-loaded externals from another
%  path) and that it exports a usable entry point or non-empty export list.
target_module_appears_sound(Module, AbsPath) :-
    module_property(Module, file(Loaded)),
    absolute_file_name(Loaded, LoadedAbs, [access(read), file_errors(fail)]),
    absolute_file_name(AbsPath, WantAbs, [access(read), file_errors(fail)]),
    LoadedAbs == WantAbs,
    (   current_predicate(Module:compile_predicate/3)
    ;   current_predicate(Module:compile_predicate_to_go/3)
    ;   current_predicate(Module:compile_predicate_to_rust/3)
    ;   current_predicate(Module:compile_predicate_to_typr/3)
    ;   module_property(Module, exports(Exports)),
        Exports \= []
    ).

%% fail_installed_target_load(+Target, +Module, +AbsPath, +Reason)
%  Record failure, poison the process, then throw target_load_failed.
fail_installed_target_load(Target, Module, AbsPath, Reason) :-
    record_failed_source(Module, AbsPath, Reason),
    poison_target_load_process(target_load_failed(Target, Reason)),
    report_target_load_failed(Target, Reason).

%% poison_target_load_process(+FirstFailure)
poison_target_load_process(FirstFailure) :-
    (   target_load_process_poison(_)
    ->  true
    ;   assertz(target_load_process_poison(FirstFailure))
    ).

%% reject_if_process_poisoned(+Target)
reject_if_process_poisoned(Target) :-
    target_load_process_poison(FirstFailure),
    !,
    report_target_load_failed(Target, process_poisoned(FirstFailure)).
reject_if_process_poisoned(_).

record_failed_source(Module, AbsPath, Reason) :-
    retractall(verified_target_source(Module, AbsPath, _)),
    retractall(failed_target_source(Module, AbsPath, _)),
    assertz(failed_target_source(Module, AbsPath, Reason)).

record_failed_missing(Module) :-
    % Preflight omission bookkeeping only — does NOT poison the process.
    module_expected_base(Module, Base),
    (   absolute_file_name(Base, AbsPath,
                           [file_type(prolog), access(none), file_errors(fail)])
    ->  record_failed_source(Module, AbsPath, missing_file)
    ;   atomic_list_concat([Base, '.pl'], Guess),
        record_failed_source(Module, Guess, missing_file)
    ).

capture_target_load_message(error(existence_error(source_sink, Path), _), error, _) :-
    !,
    assertz(captured_load_issue(missing_source(Path))).
capture_target_load_message(error(syntax_error(Desc), Context), error, _) :-
    !,
    assertz(captured_load_issue(syntax_error(Desc, Context))).
capture_target_load_message(error(Formal, Context), error, _) :-
    !,
    assertz(captured_load_issue(error(Formal, Context))).
capture_target_load_message(_Term, error, Lines) :-
    !,
    flatten_message_lines(Lines, Text),
    assertz(captured_load_issue(error_message(Text))).
capture_target_load_message(_Term, warning, Lines) :-
    message_lines_indicate_directive_failed(Lines),
    !,
    flatten_message_lines(Lines, Text),
    assertz(captured_load_issue(directive_failed_warning(Text))).
capture_target_load_message(_, _, _) :-
    fail.

message_lines_indicate_directive_failed(Lines) :-
    flatten_message_lines(Lines, Text),
    (   sub_atom(Text, _, _, _, 'directive) failed')
    ;   sub_atom(Text, _, _, _, 'Failed to load')
    ;   sub_atom(Text, _, _, _, 'directive failed')
    ;   (   sub_atom(Text, _, _, _, 'failed'),
            sub_atom(Text, _, _, _, 'directive')
        )
    ).

flatten_message_lines(Lines, Atom) :-
    with_output_to(atom(Atom), write_term(Lines, [max_depth(40)])).

%% report_target_unavailable(+Target)
report_target_unavailable(Target) :-
    format(user_error,
           'Error: target ~w is not available in this installation~n',
           [Target]),
    throw(error(target_unavailable(Target),
                context(target_registry:ensure_target_available/1,
                        'target is not available in this installation'))).

%% report_target_load_failed(+Target, +Reason)
report_target_load_failed(Target, Reason) :-
    format(user_error,
           'Error: target ~w failed to load cleanly: ~w~n',
           [Target, Reason]),
    throw(error(target_load_failed(Target, Reason),
                context(target_registry:ensure_target_available/1,
                        'target module load failed'))).

%% load_all_compiler_targets
%  Compatibility helper: eagerly load every target module that
%  recursive_compiler historically imported. Does NOT swallow errors —
%  missing modules throw target_unavailable; broken modules throw
%  target_load_failed.
load_all_compiler_targets :-
    compiler_target_modules(Modules),
    maplist(load_compiler_target_module_strict, Modules).

load_compiler_target_module_strict(Module) :-
    (   verified_target_module(Module)
    ->  true
    ;   module_to_target_name(Module, Target),
        ensure_target_module_available(Target, Module)
    ).

%% module_to_target_name(+Module, -Target)
%  go_target → go; csharp_native_target → csharp_native; etc.
module_to_target_name(Module, Target) :-
    atom_concat(Target, '_target', Module), !.
module_to_target_name(Module, Module).

%% compile_to_target(+Target, +Pred/Arity, +Options, -Code)
%  Unified dispatch to target modules that export compile_predicate/3.
compile_to_target(Target, PredArity, Options, Code) :-
    (   target_module(Target, Module)
    ->  ensure_target_module_available(Target, Module),
        (   current_predicate(Module:compile_predicate/3)
        ->  Module:compile_predicate(PredArity, Options, Code)
        ;   format(user_error,
                   'Error: target ~w module ~w has no compile_predicate/3 entry point~n',
                   [Target, Module]),
            fail
        )
    ;   format('Error: No module registered for target ~w~n', [Target]),
        fail
    ).

%% ============================================
%% Capability Queries
%% ============================================

%% target_has_capability(+Target, +Capability)
%  Check if a target has a specific capability.
%
target_has_capability(Target, Capability) :-
    target_capabilities(Target, Caps),
    member(Capability, Caps).

%% targets_with_capability(+Capability, -Targets)
%  Find all targets that have a specific capability.
%
targets_with_capability(Capability, Targets) :-
    findall(T, target_has_capability(T, Capability), Targets).
