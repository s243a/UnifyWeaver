% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Compile the small cross-target parity programs to JavaScript WAM and
% Rust WAM (Value interpreter; Cells is the same crate with UW_WAM_CELLS).
% Keyed lookup uses clause search, not the Rust T9 fact-table path.
%
%   swipl -q -g true -t halt benchmarks/cross_target_wam_parity/compile.pl -- Root OutDir

:- initialization(main, main).

main :-
    current_prolog_flag(argv, Argv),
    (   append(_, ['--', Root, OutDir], Argv) -> true
    ;   Argv = [Root, OutDir] -> true
    ;   format(user_error, 'usage: compile.pl -- Root OutDir~n', []),
        halt(2)
    ),
    atom_string(RootA, Root),
    atom_string(OutA, OutDir),
    compile_all(RootA, OutA).

compile_all(Root, OutDir) :-
    directory_file_path(Root, 'src/unifyweaver/targets/wam_javascript_target.pl', JsTarget),
    directory_file_path(Root, 'src/unifyweaver/targets/wam_rust_target.pl', RsTarget),
    directory_file_path(Root, 'tests/wam_conformance_fixtures.pl', Fixtures),
    user:consult(Fixtures),
    use_module(JsTarget, [write_wam_javascript_project/3]),
    use_module(RsTarget, [write_wam_rust_project/3]),
    install_lookup_program,
    install_retry_program,
    compile_js(OutDir, lookup, [user:edge/2, user:lookup/2], js_parity_lookup),
    compile_js(OutDir, fib, [user:cfib/2], js_parity_fib),
    compile_js(OutDir, member, [user:cmem/2], js_parity_member),
    compile_js(OutDir, retry,
        [user:js_retry_item/1, user:js_retry_keep/1, user:js_retry_nested/1,
         user:js_retry_fail_branch/1, user:js_retry_enum/1],
        js_parity_retry),
    compile_rs(OutDir, lookup, [user:edge/2, user:lookup/2], uw_parity_lookup),
    compile_rs(OutDir, fib, [user:cfib/2], uw_parity_fib),
    compile_rs(OutDir, member, [user:cmem/2], uw_parity_member),
    compile_rs(OutDir, retry,
        [user:js_retry_item/1, user:js_retry_keep/1, user:js_retry_nested/1,
         user:js_retry_fail_branch/1, user:js_retry_enum/1],
        uw_parity_retry).

compile_js(OutDir, Name, Preds, Module) :-
    directory_file_path(OutDir, Name, ProgDir),
    directory_file_path(ProgDir, jsproj, JsDir),
    write_wam_javascript_project(Preds,
        [emit_mode(interpreter), module_name(Module)], JsDir).

compile_rs(OutDir, Name, Preds, Module) :-
    directory_file_path(OutDir, Name, ProgDir),
    directory_file_path(ProgDir, rsproj, RsDir),
    % Keep keyed lookup on clause search. Default T9 inlining would make
    % Rust fact-table work look like the JS try/retry clause walk.
    write_wam_rust_project(Preds,
        [module_name(Module), no_kernels(true), fact_table_inline(false)], RsDir).

install_lookup_program :-
    retractall(user:edge(_, _)),
    retractall(user:lookup(_, _)),
    forall(between(0, 199, N),
           ( atom_concat(k, N, Key),
             assertz(user:edge(Key, N)) )),
    assertz((user:lookup(K, X) :- user:edge(K, X))).

install_retry_program :-
    retractall(user:js_retry_item(_)),
    retractall(user:js_retry_keep(_)),
    retractall(user:js_retry_nested(_)),
    retractall(user:js_retry_fail_branch(_)),
    retractall(user:js_retry_enum(_)),
    assertz(user:js_retry_item(a)),
    assertz(user:js_retry_item(b)),
    assertz(user:js_retry_item(a)),
    assertz(user:js_retry_keep(a)),
    assertz(user:js_retry_keep(b)),
    assertz((user:js_retry_nested(X) :-
        user:js_retry_item(X),
        user:js_retry_keep(X))),
    assertz((user:js_retry_fail_branch(X) :-
        user:js_retry_nested(X),
        fail)),
    assertz((user:js_retry_enum(X) :-
        user:js_retry_fail_branch(X))),
    assertz((user:js_retry_enum(X) :-
        user:js_retry_nested(X))).
