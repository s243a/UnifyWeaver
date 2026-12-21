% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Compile the shared conformance cfib/2 and cmem/2 programs, plus the
% retry-enumeration fixture, to the JavaScript WAM interpreter.
% Invoked by run.sh; not a unit test.
%
%   swipl -q -g true -t halt benchmarks/js_wam_fib_member/compile.pl -- Root OutDir

:- initialization(main, main).

main :-
    current_prolog_flag(argv, Argv),
    (   append(_, ['--', Root, OutDir], Argv)
    ->  true
    ;   Argv = [Root, OutDir]
    ->  true
    ;   format(user_error, 'usage: compile.pl -- Root OutDir~n', []),
        halt(2)
    ),
    atom_string(RootAtom, Root),
    atom_string(OutAtom, OutDir),
    compile_one(RootAtom, OutAtom).

compile_one(Root, OutDir) :-
    directory_file_path(Root, 'src/unifyweaver/targets/wam_javascript_target.pl', Target),
    directory_file_path(Root, 'tests/wam_conformance_fixtures.pl', Fixtures),
    user:consult(Fixtures),
    use_module(Target, [write_wam_javascript_project/3]),
    directory_file_path(OutDir, fib, FibDir),
    directory_file_path(OutDir, member, MemDir),
    directory_file_path(OutDir, retry, RetryDir),
    write_wam_javascript_project([user:cfib/2],
        [emit_mode(interpreter), module_name(js_wam_bench_fib)], FibDir),
    write_wam_javascript_project([user:cmem/2],
        [emit_mode(interpreter), module_name(js_wam_bench_member)], MemDir),
    install_retry_program,
    write_wam_javascript_project(
        [user:js_retry_item/1, user:js_retry_keep/1, user:js_retry_nested/1,
         user:js_retry_fail_branch/1, user:js_retry_enum/1],
        [emit_mode(interpreter), module_name(js_wam_bench_retry)], RetryDir).

% Same nested-fail / duplicate fixture as tests/test_wam_javascript_retry_enum.pl.
% Ordered answers of js_retry_enum/1 are a, b, a.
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
