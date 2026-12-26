:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% Declared target-module load dependencies for lazy loading.
% Kept in sync with scripts/audit_target_load_deps.py (literal
% use_module/reexport/consult/ensure_loaded/include edges under
% src/unifyweaver/targets/, including nested helper files).
%
% Shared retained files (not packaged with a filtered targets archive):
%   - library(...) system modules
%   - ../core/..., ../bindings/..., ../sources/... (and ../../ variants)
% Dynamic / computed load paths are NOT declared here; see
% target_module_dynamic_load_exceptions/1. A packaging manifest belongs
% in a later filtered-archive PR.

:- module(target_load_deps, [
    target_module_depends/2,          % +Module, -PeerTargetModules
    target_module_nested_depends/2,   % +Module, -RelativePaths
    target_module_dynamic_load_exceptions/1, % -Notes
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
target_module_depends(rattle_target, [wam_target]).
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
% Relative to the targets/ directory. Checked for every member of a
% module's peer closure before load. Recursive audit of helper files
% feeds this list (scripts/audit_target_load_deps.py).

target_module_nested_depends(clojure_target, [
    'clojure_runtime/custom_clojure'
]).
target_module_nested_depends(csharp_target, [
    'common_generator',
    'csharp_runtime/custom_csharp'
]).
target_module_nested_depends(go_target, [
    'common_generator',
    'go_runtime/custom_go'
]).
target_module_nested_depends(lua_target, [
    'common_generator'
]).
target_module_nested_depends(prolog_target, [
    'prolog_constraints',
    'prolog_dialects'
]).
target_module_nested_depends(python_codon_target, [
    'python_runtime/custom_codon'
]).
target_module_nested_depends(python_cython_target, [
    'python_runtime/custom_cython'
]).
target_module_nested_depends(python_mypyc_target, [
    'python_runtime/custom_mypyc'
]).
target_module_nested_depends(python_nuitka_target, [
    'python_runtime/custom_nuitka'
]).
target_module_nested_depends(python_numba_target, [
    'python_runtime/custom_numba'
]).
target_module_nested_depends(python_pyodide_target, [
    'python_runtime/custom_pyodide'
]).
target_module_nested_depends(python_target, [
    'common_generator',
    'python_runtime/custom_python'
]).
target_module_nested_depends(r_target, [
    'common_generator',
    'type_declarations'
]).
target_module_nested_depends(rattle_target, [
    'rattle_runtime/rattle_inline',
    'rattle_wam'
]).
target_module_nested_depends(rust_target, [
    'rust_runtime/custom_rust'
]).
target_module_nested_depends(typescript_target, [
    'typescript_runtime/custom_chart',
    'typescript_runtime/custom_typescript',
    'typescript_source_compiler'
]).
target_module_nested_depends(typr_target, [
    'type_declarations'
]).
target_module_nested_depends(wam_target, [
    'wam_text_parser'
]).
target_module_nested_depends(wam_circuit_target, [
    'wam_circuit_ir'
]).
target_module_nested_depends(wam_clojure_target, [
    'wam_clojure_lowered_emitter',
    'wam_ite_structurer'
]).
target_module_nested_depends(wam_cpp_target, [
    'wam_clause_chain',
    'wam_cpp_lowered_emitter',
    'wam_cpp_templates',
    'wam_ite_structurer',
    'wam_runtime_parser_capability',
    'wam_text_parser'
]).
target_module_nested_depends(wam_elixir_target, [
    'wam_elixir_lowered_emitter',
    'wam_elixir_utils',
    'wam_ir_mode',
    'wam_runtime_parser_capability',
    'wam_text_parser'
]).
target_module_nested_depends(wam_fsharp_target, [
    'wam_clause_chain',
    'wam_fsharp_lowered_emitter',
    'wam_ite_structurer',
    'wam_runtime_parser_capability',
    'wam_text_parser'
]).
target_module_nested_depends(wam_go_target, [
    'wam_clause_chain',
    'wam_go_lowered_emitter',
    'wam_go_templates',
    'wam_ite_structurer',
    'wam_runtime_parser_capability',
    'wam_text_parser'
]).
target_module_nested_depends(wam_haskell_target, [
    'wam_clause_chain',
    'wam_haskell_lowered_emitter',
    'wam_ite_structurer',
    'wam_runtime_parser_capability',
    'wam_text_parser'
]).
target_module_nested_depends(wam_javascript_target, [
    'wam_clause_chain',
    'wam_ite_structurer',
    'wam_javascript_lowered_emitter',
    'wam_text_parser'
]).
target_module_nested_depends(wam_kotlin_target, [
    'wam_clause_chain',
    'wam_kotlin_lowered_emitter',
    'wam_text_parser'
]).
target_module_nested_depends(wam_llvm_target, [
    'wam_clause_chain',
    'wam_ite_structurer',
    'wam_llvm_lowered_emitter',
    'wam_text_parser'
]).
target_module_nested_depends(wam_lua_target, [
    'wam_clause_chain',
    'wam_ir_mode',
    'wam_ite_structurer',
    'wam_lua_lowered_emitter',
    'wam_runtime_parser_capability',
    'wam_text_parser'
]).
target_module_nested_depends(wam_python_target, [
    'wam_ir_mode',
    'wam_ite_structurer',
    'wam_python_lowered_emitter',
    'wam_runtime_parser_capability',
    'wam_text_parser'
]).
target_module_nested_depends(wam_r_target, [
    'wam_clause_chain',
    'wam_ir_mode',
    'wam_ite_structurer',
    'wam_r_lowered_emitter',
    'wam_runtime_parser_capability',
    'wam_text_parser'
]).
target_module_nested_depends(wam_rust_target, [
    'wam_clause_chain',
    'wam_ite_structurer',
    'wam_runtime_parser_capability',
    'wam_rust_lowered_emitter',
    'wam_rust_reg',
    'wam_text_parser'
]).
target_module_nested_depends(wam_scala_target, [
    'wam_clause_chain',
    'wam_ite_structurer',
    'wam_scala_lowered_emitter',
    'wam_text_parser'
]).
target_module_nested_depends(wam_wat_target, [
    'wam_clause_chain',
    'wam_ite_structurer',
    'wam_wat_lowered_emitter',
    'wam_text_parser'
]).

%% ============================================
%% Dynamic / non-literal load exceptions
%% ============================================
% Paths that cannot be recovered from a static scan of quoted/bare load
% directives. Conservatively retained with the shared tree (core/bindings/
% sources/library), not with a filtered targets-only archive.

target_module_dynamic_load_exceptions([
    note('file_search_path / library(...) aliases resolve outside targets/'),
    note('computed absolute/relative paths built at runtime are not declared'),
    note('module aliases that expand via user:file_search_path are shared'),
    note('wam_target loads wam_text_parser via ../targets/wam_text_parser — declared as nested helper on wam_target')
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
