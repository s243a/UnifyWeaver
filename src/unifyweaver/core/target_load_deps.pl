:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% Declared target-module load dependencies for lazy loading.
% Kept in sync with a static audit of literal use_module/reexport/
% consult/ensure_loaded edges under src/unifyweaver/targets/
% (see scripts/audit_target_load_deps.pl). Nested non-target helpers
% are declared separately; a packaging manifest belongs in a later PR.

:- module(target_load_deps, [
    target_module_depends/2,          % +Module, -PeerTargetModules
    target_module_nested_depends/2,   % +Module, -RelativePaths
    compiler_target_modules/1,        % -Modules
    target_module_closure/2,          % +Module, -Dep (cycle-safe)
    target_module_closure_set/2       % +Module, -SortedModulesIncludingSelf
]).

:- use_module(library(lists)).
:- use_module(library(ordsets)).

%% ============================================
%% Peer target → target edges (static audit)
%% ============================================
% Only *_target modules. Cycle-free DAG as of the audit.

target_module_depends(csharp_query_target, [csharp_target]).
target_module_depends(csharp_target, [csharp_native_target]).
target_module_depends(clojurescript_target, [clojure_target]).
target_module_depends(typr_target, [r_target]).
target_module_depends(wat_target, [llvm_target]).
target_module_depends(rust_target, [wam_target, wam_rust_target]).
target_module_depends(wam_rust_target, [wam_target]).
target_module_depends(vanilla_js_target, [typescript_target]).
target_module_depends(annotated_js_target, [typescript_target]).
target_module_depends(python_codon_target, [python_target]).
target_module_depends(python_cython_target, [python_target]).
target_module_depends(python_fuzzy_target, [python_target]).
target_module_depends(python_mypyc_target, [python_target]).
target_module_depends(python_nuitka_target, [python_target]).
target_module_depends(python_numba_target, [python_target]).
target_module_depends(python_pyodide_target, [python_target]).
target_module_depends(wam_c_target, [wam_target]).
target_module_depends(wam_circuit_target, [wam_target]).
target_module_depends(wam_clojure_target, [wam_target, clojurescript_target]).
target_module_depends(wam_cpp_target, [wam_target]).
target_module_depends(wam_elixir_target, [wam_target]).
target_module_depends(wam_fsharp_target, [wam_target]).
target_module_depends(wam_go_target, [wam_target, go_target]).
target_module_depends(wam_haskell_target, [wam_target]).
target_module_depends(wam_ilasm_target, [wam_target]).
target_module_depends(wam_javascript_target, [wam_target]).
target_module_depends(wam_jvm_target, [wam_target]).
target_module_depends(wam_kotlin_target, [kotlin_target, wam_target]).
target_module_depends(wam_llvm_target, [wam_target]).
target_module_depends(wam_lua_target, [wam_target]).
target_module_depends(wam_python_target, [wam_target]).
target_module_depends(wam_r_target, [wam_target]).
target_module_depends(wam_scala_target, [wam_target]).
target_module_depends(wam_wat_target, [wam_target]).

%% ============================================
%% Nested non-target helpers under targets/
%% ============================================
% Relative to the target module's directory. Declared for filtered-archive
% planning; checked at load when present so missing helpers fail clearly.

target_module_nested_depends(csharp_target, [
    'common_generator',
    'csharp_runtime/custom_csharp'
]).
target_module_nested_depends(go_target, [
    'common_generator',
    'go_runtime/custom_go'
]).
target_module_nested_depends(rust_target, [
    'rust_runtime/custom_rust'
]).
target_module_nested_depends(clojure_target, [
    'clojure_runtime/custom_clojure'
]).
target_module_nested_depends(typr_target, [
    'type_declarations'
]).
target_module_nested_depends(r_target, [
    'common_generator',
    'type_declarations'
]).
target_module_nested_depends(lua_target, [
    'common_generator'
]).
target_module_nested_depends(typescript_target, [
    'typescript_runtime/custom_typescript',
    'typescript_runtime/custom_chart',
    'typescript_source_compiler'
]).
target_module_nested_depends(python_target, [
    'common_generator',
    'python_runtime/custom_python'
]).
target_module_nested_depends(wam_target, [
    'wam_text_parser'
]).

%% ============================================
%% Former recursive_compiler eager import list
%% ============================================

compiler_target_modules([
    awk_target,
    csharp_query_target,
    csharp_native_target,
    go_target,
    rust_target,
    java_target,
    kotlin_target,
    scala_target,
    clojure_target,
    clojurescript_target,
    jython_target,
    elixir_target,
    typr_target,
    r_target,
    c_target,
    haskell_target,
    fsharp_target,
    lua_target,
    cpp_target,
    ruby_target,
    perl_target,
    typescript_target,
    python_target,
    wat_target,
    jamaica_target,
    krakatau_target,
    llvm_target,
    vbnet_target,
    ilasm_target
]).

%% ============================================
%% Cycle-safe closure
%% ============================================

%% target_module_closure(+Module, -Dep)
%  Transitive peer deps of Module, excluding Module itself. Skips cycles.
target_module_closure(Module, Dep) :-
    target_module_closure_(Module, Dep, [Module]).

target_module_closure_(Module, Dep, Visited) :-
    target_module_depends(Module, Deps),
    member(D0, Deps),
    \+ memberchk(D0, Visited),
    (   Dep = D0
    ;   target_module_closure_(D0, Dep, [D0|Visited])
    ).

%% target_module_closure_set(+Module, -SortedSet)
%  Module plus all transitive peer deps, sorted.
target_module_closure_set(Module, Sorted) :-
    findall(D, target_module_closure(Module, D), Deps0),
    sort([Module|Deps0], Sorted).
