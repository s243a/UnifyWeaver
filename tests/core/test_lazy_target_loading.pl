:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% Regression tests for lazy target module loading:
%   (a) compiler_driver loads without other target modules on disk
%   (b) non-bash targets load on demand and still generate code
%   (c) omitted target modules raise target_unavailable, bash still works
%
% Run from repo root:
%   swipl -q -g "consult('tests/core/test_lazy_target_loading'),
%                (test_lazy_target_loading -> halt(0) ; halt(1))" -t "halt(1)"

:- module(test_lazy_target_loading, [test_lazy_target_loading/0]).

:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(readutil)).

test_lazy_target_loading :-
    run_tests([lazy_target_loading]).

%% True when Module was loaded from a source file (not an empty stub
%% created by a Module:Goal reference in another file).
module_loaded_from_file(Module) :-
    module_property(Module, file(_)).

setup_person_fact :-
    retractall(user:person(_)),
    assertz(user:person(alice)).

cleanup_person_fact :-
    retractall(user:person(_)).

:- begin_tests(lazy_target_loading).

% (a) Loading compiler_driver + bash compile must not load go_target (etc.).
test(bash_does_not_load_other_targets, [
    setup(setup_person_fact),
    cleanup(cleanup_person_fact)
]) :-
    use_module('src/unifyweaver/core/compiler_driver'),
    \+ module_loaded_from_file(go_target),
    \+ module_loaded_from_file(rust_target),
    \+ module_loaded_from_file(python_target),
    \+ module_loaded_from_file(awk_target),
    \+ module_loaded_from_file(csharp_target),
    \+ module_loaded_from_file(wat_target),
    \+ module_loaded_from_file(llvm_target),
    once(recursive_compiler:compile_recursive(person/1, [target(bash)], BashCode)),
    atom_string(BashCode, BashStr),
    once(sub_string(BashStr, _, _, _, "person")),
    \+ module_loaded_from_file(go_target),
    \+ module_loaded_from_file(csharp_target),
    \+ module_loaded_from_file(wat_target).

% (b) Compiling with go loads go_target and produces Go output.
test(go_loads_on_demand, [
    setup(setup_person_fact),
    cleanup(cleanup_person_fact)
]) :-
    use_module('src/unifyweaver/core/compiler_driver'),
    recursive_compiler:compile_recursive(person/1, [target(go)], GoCode),
    module_loaded_from_file(go_target),
    atom_string(GoCode, GoStr),
    (   sub_string(GoStr, _, _, _, "package ")
    ;   sub_string(GoStr, _, _, _, "func ")
    ;   sub_string(GoStr, _, _, _, "person")
    ), !.

% (b) csharp chain: query path loads csharp_target (and native transitively).
test(csharp_chain_loads_on_demand, [
    setup(setup_person_fact),
    cleanup(cleanup_person_fact)
]) :-
    use_module('src/unifyweaver/core/compiler_driver'),
    recursive_compiler:compile_recursive(person/1, [target(csharp)], CsCode),
    module_loaded_from_file(csharp_target),
    module_loaded_from_file(csharp_native_target),
    atom_string(CsCode, CsStr),
    once(sub_string(CsStr, _, _, _, "person")).

% (b) wat chain: loading wat pulls llvm via wat_target's use_module.
test(wat_chain_loads_llvm, [
    setup(setup_person_fact),
    cleanup(cleanup_person_fact)
]) :-
    use_module('src/unifyweaver/core/compiler_driver'),
    recursive_compiler:compile_recursive(person/1, [target(wat)], WatCode),
    module_loaded_from_file(wat_target),
    module_loaded_from_file(llvm_target),
    atom_string(WatCode, WatStr),
    (   sub_string(WatStr, _, _, _, "module")
    ;   sub_string(WatStr, _, _, _, "person")
    ;   WatStr \= ""
    ), !.

% (c) Omitted go_target.pl in a fresh process -> target_unavailable;
%     bash still compiles. Uses a subprocess so prior tests that loaded
%     go_target cannot mask the missing file.
test(omitted_target_unavailable_error) :-
    absolute_file_name('src/unifyweaver/targets/go_target.pl', GoPath,
                       [access(read), file_errors(fail)]),
    atom_concat(GoPath, '.omitted_for_lazy_target_test', Hidden),
    Goal = 'assertz(user:person(alice)), use_module(\'src/unifyweaver/core/compiler_driver\'), recursive_compiler:compile_recursive(person/1, [target(bash)], Bash), atom_string(Bash, BS), sub_string(BS, _, _, _, "person"), catch(recursive_compiler:compile_recursive(person/1, [target(go)], _), E, true), (nonvar(E), E = error(target_unavailable(go), _) -> halt(0) ; (format(user_error, \'unexpected: ~w~n\', [E]), halt(2)))',
    setup_call_cleanup(
        rename_file(GoPath, Hidden),
        (
            process_create(path(swipl),
                ['-q', '-g', Goal, '-t', 'halt(1)'],
                [stdout(pipe(Out)), stderr(pipe(Err)), process(PID)]),
            read_stream_to_codes(Out, OutCodes),
            read_stream_to_codes(Err, ErrCodes),
            close(Out),
            close(Err),
            process_wait(PID, Status),
            atom_codes(OutAtom, OutCodes),
            atom_codes(ErrAtom, ErrCodes),
            (   Status == exit(0)
            ->  true
            ;   format(user_error,
                       'omitted-target subprocess failed: status=~w~nstdout=~w~nstderr=~w~n',
                       [Status, OutAtom, ErrAtom]),
                fail
            ),
            sub_atom(ErrAtom, _, _, _, 'not available in this installation')
        ),
        (   exists_file(Hidden)
        ->  rename_file(Hidden, GoPath)
        ;   true
        )
    ), !.

:- end_tests(lazy_target_loading).
