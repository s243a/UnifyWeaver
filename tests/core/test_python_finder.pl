:- encoding(utf8).
% Tests for python_finder.pl.
% Run: swipl -q -g run_tests -t halt tests/core/test_python_finder.pl
%
% Interpreters are faked with bash functions, so results do not depend on
% which Pythons are installed.

:- module(test_python_finder, []).

:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module('../../src/unifyweaver/core/python_finder').
:- use_module('../../src/unifyweaver/glue/native_glue').
:- use_module('../../src/unifyweaver/glue/shell_glue').

%% run_bash(+Parts, -Output, -Status)
run_bash(Parts, Output, Status) :-
    atomic_list_concat(Parts, '\n', Script),
    process_create(path(bash), ['-s'],
                   [stdin(pipe(In)), stdout(pipe(Out)), stderr(null), process(Pid)]),
    set_stream(In, newline(posix)),
    format(In, '~w~n', [Script]),
    close(In),
    read_string(Out, _, Raw),
    close(Out),
    process_wait(Pid, Status),
    normalize_space(string(Output), Raw).

% The Store alias exits 49 (Git Bash) without running anything.
stub(Name, Def) :- format(atom(Def), '~w() { return 49; }', [Name]).
works(Name, Def) :- format(atom(Def), '~w() { return 0; }', [Name]).

found(Fakes, Output, Status) :-
    python_setup_bash(script, Setup),
    append([['set -euo pipefail'], Fakes, [Setup, 'echo "$_uw_py"']], Parts),
    run_bash(Parts, Output, Status).

:- begin_tests(python_finder).

test(prefers_python3, Out-St == "python3"-exit(0)) :-
    works(python3, A), works(python, B),
    found([A, B], Out, St).

test(skips_store_stub, Out-St == "python"-exit(0)) :-
    stub(python3, A), works(python, B),
    found([A, B], Out, St).

test(falls_back_to_launcher, Out-St == "fake_python"-exit(0)) :-
    stub(python3, A), stub(python, B), works(fake_python, C),
    found([A, B, C, 'py() { printf "fake_python\r\n"; }'], Out, St).

test(rejects_unusable_launcher_result, Out-St == ""-exit(127)) :-
    stub(python3, A), stub(python, B),
    found([A, B, 'py() { echo no_such_python; }'], Out, St).

test(none_found, Out-St == ""-exit(127)) :-
    stub(python3, A), stub(python, B), stub(py, C),
    found([A, B, C], Out, St).

% Runs the real check under a real Python, with the reported version faked.
test(rejects_python2, [condition(find_python3(_)), Out-St == ""-exit(127)]) :-
    find_python3(Python),
    format(atom(Fake),
           'python() { "~w" -c "import sys; sys.version_info = (2, 7); exec(sys.argv[1])" "$2"; }',
           [Python]),
    stub(python3, A), stub(py, B),
    found([A, Fake, B], Out, St).

test(probe_leaves_stdin_alone, Out-St == "data"-exit(0)) :-
    python_setup_bash(function, Setup),
    run_bash(['python3() { cat >/dev/null; }', 'f() {', Setup, 'cat', '}',
              'echo data | f'], Out, St).

test(function_survives_export, Out-St == "python3"-exit(0)) :-
    python_setup_bash(function, Setup),
    run_bash(['python3() { return 0; }', 'f() {', Setup, 'echo "$_uw_py"', '}',
              'export -f python3 f', 'bash -c f'], Out, St).

test(no_setup_without_python_steps, [nondet]) :-
    generate_pipeline([step(a, awk, 'a.awk', [])], [], Script),
    \+ sub_atom(Script, _, _, _, '_uw_').

% GNU parallel evaluates its command in a new shell; the fake does the same.
test(parallel_keeps_interpreter_path_intact,
     [nondet, Out-St == "<C:\\My Python\\p.exe><s.py>"-exit(0)]) :-
    generate_native_pipeline([step(a, python, 's.py', [])], [parallel(true)], Script),
    sub_atom(Script, Start, _, _, 'cat \\'),
    sub_atom(Script, Start, _, 0, Pipeline),
    run_bash(['show() { printf "<%s>" "$@"; }', 'export -f show',
              'parallel() { shift 3; bash -c "show $*"; }',
              'export _uw_py="C:\\My Python\\p.exe"', Pipeline], Out, St).

:- end_tests(python_finder).
