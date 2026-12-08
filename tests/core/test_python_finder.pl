:- encoding(utf8).
% Tests for python_finder.pl.
% Run: swipl -q -g run_tests -t halt tests/core/test_python_finder.pl
%
% Interpreters are faked with small scripts in a temporary directory that
% replaces PATH, so results do not depend on which Pythons are installed.

:- module(test_python_finder, []).

:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(lists)).
:- use_module('../../src/unifyweaver/core/python_finder').
:- use_module('../../src/unifyweaver/glue/native_glue').
:- use_module('../../src/unifyweaver/glue/shell_glue').
:- use_module('../../src/unifyweaver/sources/xml_source').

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
    split_string(Raw, "", "\r\n", [Output]).

%% sandbox(+Fakes, -Lines)
%  Bash that creates each File-Body under $d and sets PATH to $d/a:$d/b.
sandbox(Fakes, Lines) :-
    findall(Line,
            ( member(File-Body, Fakes),
              format(atom(Line), 'fake "~w" <<\'FAKE\'~n~w~nFAKE', [File, Body]) ),
            FakeLines),
    append([ [ 'set -euo pipefail',
               'd="$(mktemp -d)"; rm="$(type -P rm)"; cat="$(type -P cat)"; chmod="$(type -P chmod)"',
               'trap \'"$rm" -rf "$d"\' EXIT',
               'mkdir "$d/a" "$d/b"',
               'fake() { { echo "#!$BASH"; "$cat"; } > "$d/$1"; "$chmod" +x "$d/$1"; }' ],
             FakeLines,
             [ 'export d cat', 'PATH="$d/a:$d/b"' ] ], Lines).

%% found(+Fakes, +Check, -Output, -Status)
%  Output is the chosen interpreter, relative to the sandbox.
found(Fakes, Check, Output, Status) :-
    sandbox(Fakes, Sandbox),
    python_setup_bash(script, Check, Setup),
    append(Sandbox, [Setup, 'echo "${_uw_py#"$d/"}"'], Parts),
    run_bash(Parts, Output, Status).

% The Store alias exits 49 (Git Bash) without running anything.
stub('exit 49').
works('exit 0').
no_lxml('[[ "$2" != *lxml* ]]').
% Succeeds only for py -3, and prints a Windows line ending.
launcher('[[ "$1" == -3 ]] && printf "%s\\r\\n" "$d/real python"').

:- begin_tests(python_finder).

test(prefers_python3, Out-St == "b/python3"-exit(0)) :-
    works(W),
    found(['a/python'-W, 'b/python3'-W], pass, Out, St).

test(skips_store_stub, Out-St == "a/python"-exit(0)) :-
    stub(S), works(W),
    found(['a/python3'-S, 'a/python'-W], pass, Out, St).

test(finds_python3_behind_stub, Out-St == "b/python3"-exit(0)) :-
    stub(S), works(W),
    found(['a/python3'-S, 'b/python3'-W], pass, Out, St).

% A venv's python should win over an unrelated python3 further down PATH.
test(first_python_beats_hidden_python3, Out-St == "a/python"-exit(0)) :-
    stub(S), works(W),
    found(['a/python3'-S, 'a/python'-W, 'b/python3'-W], pass, Out, St).

test(uses_launcher_with_version_3, Out-St == "real python"-exit(0)) :-
    stub(S), works(W), launcher(L),
    found(['a/python3'-S, 'a/py'-L, 'real python'-W], pass, Out, St).

test(rejects_unusable_launcher_result, Out-St == ""-exit(127)) :-
    launcher(L),
    found(['a/py'-L], pass, Out, St).

test(none_found, Out-St == ""-exit(127)) :-
    stub(S),
    found(['a/python3'-S, 'a/python'-S, 'a/py'-S], pass, Out, St).

test(check_skips_python_without_module, Out-St == "a/python"-exit(0)) :-
    no_lxml(N), works(W),
    found(['a/python3'-N, 'a/python'-W], 'from lxml import etree', Out, St).

test(check_fails_if_no_python_has_module, Out-St == ""-exit(127)) :-
    no_lxml(N),
    found(['a/python3'-N, 'a/python'-N], 'from lxml import etree', Out, St).

% The generated XML script itself must pick the Python that has lxml.
test(xml_iterparse_uses_python_with_lxml, [nondet, Out-St == "chosen"-exit(0)]) :-
    no_lxml(N),
    xml_source:compile_source(x/1, [xml_file('x.xml'), tags([t]), engine(iterparse)], [], Code),
    sandbox(['a/python3'-N, 'a/python'-'[[ "$1" == -c ]] || echo chosen'], Sandbox),
    append(Sandbox, ['set +u', Code, 'x'], Parts),
    run_bash(Parts, Out, St).

% Runs the real probe under a real Python, with the reported version faked.
test(rejects_python2, [condition(find_python3(_)), Out-St == ""-exit(127)]) :-
    find_python3(Python),
    format(atom(Fake),
           '"~w" -c "import sys; sys.version_info = (2, 7); exec(sys.argv[1])" "$2"',
           [Python]),
    found(['a/python'-Fake], pass, Out, St).

test(probe_leaves_stdin_alone, Out-St == "data"-exit(0)) :-
    sandbox(['a/python3'-'"$cat" >/dev/null'], Sandbox),
    python_setup_bash(function, Setup),
    append(Sandbox, ['f() {', Setup, '"$cat"', '}', 'echo data | f'], Parts),
    run_bash(Parts, Out, St).

test(function_survives_export, Out-St == "a/python3"-exit(0)) :-
    works(W),
    sandbox(['a/python3'-W], Sandbox),
    python_setup_bash(function, Setup),
    append(Sandbox, ['f() {', Setup, 'echo "${_uw_py#"$d/"}"', '}',
                     'export -f f', '"$BASH" -c f'], Parts),
    run_bash(Parts, Out, St).

windows_powershell(Exe) :-
    current_prolog_flag(windows, true),
    member(Name, [powershell, pwsh]),
    absolute_file_name(path(Name), Exe,
                       [extensions([exe]), access(exist), file_errors(fail)]).

% Printing 3 is not enough: the probe must also exit 0.
test(powershell_checks_exit_code,
     [forall(windows_powershell(Exe)), Out-St == "python.cmd"-exit(0)]) :-
    python_setup_powershell(Setup),
    atomic_list_concat(
        [ '$d = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid())',
          '$null = New-Item -ItemType Directory $d',
          'try {',
          'Set-Content "$d/python3.cmd" "@echo 3", "@exit /b 9"',
          'Set-Content "$d/python.cmd" "@echo 3", "@exit /b 0"',
          '$env:PATH = $d',
          Setup,
          'Split-Path -Leaf $uwPy',
          '} finally { Remove-Item -Recurse -Force $d }',
          'exit 0' ], '\n', Script),
    tmp_file_stream(utf8, File, Stream),
    format(Stream, '~w~n', [Script]),
    close(Stream),
    format(atom(Command), 'Get-Content -Raw -LiteralPath ''~w'' | Invoke-Expression', [File]),
    process_create(Exe, ['-NoProfile', '-Command', Command],
                   [stdin(null), stdout(pipe(Pipe)), stderr(null), process(Pid)]),
    read_string(Pipe, _, Raw),
    close(Pipe),
    process_wait(Pid, St),
    split_string(Raw, "", "\r\n", [Out]).

test(path_spaces_are_kept,Path == 'C:\\Two  Spaces\\python.exe') :-
    python_finder:strip_line_ending("C:\\Two  Spaces\\python.exe\r\n", Path).

test(find_python3_returns_existing_file, [condition(find_python3(_))]) :-
    find_python3(Python),
    assertion(exists_file(Python)).

test(no_setup_without_python_steps, [nondet]) :-
    generate_pipeline([step(a, awk, 'a.awk', [])], [], Script),
    \+ sub_atom(Script, _, _, _, '_uw_').

%% parallel_args(+ScriptPath, +Parallel, -Output, -Status)
%  Run a generated parallel pipeline with an interpreter that prints its
%  arguments.  Parallel is extra bash, used to fake `parallel`.
parallel_args(ScriptPath, Parallel, Output, Status) :-
    generate_native_pipeline([step(a, python, ScriptPath, [])], [parallel(true)], Script),
    once(sub_atom(Script, Start, _, _, 'cat \\\n')),
    sub_atom(Script, Start, _, 0, Pipeline),
    sandbox(['a/my  python'-'"$cat" >/dev/null; printf "<%s>" "$@"'], Sandbox),
    append([['realpath="$PATH"'], Sandbox,
            ['PATH="$realpath"', 'export _uw_py="$d/a/my  python" DIR=dir', Parallel,
             'run() {', Pipeline, '}', 'echo data | run']], Parts),
    run_bash(Parts, Output, Status).

% GNU parallel joins its arguments and evaluates them in a new shell.
fake_parallel('parallel() { shift 3; "$BASH" -c "$*"; }').

has_gnu_parallel :-
    run_bash(['parallel --version | grep -q "GNU parallel"'], _, exit(0)).

test(parallel_quoting, [forall(parallel_case(Path, Expected)), Out-St == Expected-exit(0)]) :-
    fake_parallel(Fake),
    parallel_args(Path, Fake, Out, St).

test(gnu_parallel_quoting,
     [condition(has_gnu_parallel), forall(parallel_case(Path, Expected)),
      Out-St == Expected-exit(0)]) :-
    parallel_args(Path, '', Out, St).

parallel_case('s.py', "<s.py>").
parallel_case('O\'Brien.py', "<O'Brien.py>").
parallel_case('two  spaces.py', "<two  spaces.py>").
parallel_case('a;b&{}.py', "<a;b&{}.py>").
parallel_case('$DIR/s.py', "<dir/s.py>").

:- end_tests(python_finder).
