% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Compile the shared conformance cfib/2 and cmem/2 programs to the
% JavaScript WAM interpreter.  Invoked by run.sh; not a unit test.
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
    write_wam_javascript_project([user:cfib/2],
        [emit_mode(interpreter), module_name(js_wam_bench_fib)], FibDir),
    write_wam_javascript_project([user:cmem/2],
        [emit_mode(interpreter), module_name(js_wam_bench_member)], MemDir).
