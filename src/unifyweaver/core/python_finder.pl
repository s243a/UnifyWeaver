:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% python_finder.pl - Locate a working Python 3, including on Windows
%
% On Windows `python3` is usually the Microsoft Store app-execution alias:
% it is on PATH but exits non-zero without running anything.  So finding the
% name is not enough; each candidate runs a probe that must exit 0 and print
% a marker, uw-python3, that only a running Python 3 produces.
%
% Candidates, in order:
%   1. the first python3 on PATH (keeps existing behaviour where it works)
%   2. the first python on PATH (python.org installs and venvs on Windows;
%      may be Python 2 elsewhere)
%   3. any later python3 or python on PATH, hidden by a broken one
%   4. the Windows launcher, py -3, present even when Python is not on PATH
%
% A Check is a Python statement the interpreter must also be able to run,
% such as 'from lxml import etree'.  For find_python3/2 it must not contain
% double quotes, which process_create/3 cannot pass on Windows.
%
% Probes tell the Python install manager not to install anything: its py
% command otherwise installs Python when there is none.  They have no time
% limit, so a candidate that never exits blocks the search.
%
% Generated scripts probe on the machine that runs them, not the machine
% that generated them.

:- module(python_finder, [
    python_setup_bash/2,        % python_setup_bash(+Scope, -Code)
    python_setup_bash/3,        % python_setup_bash(+Scope, +Check, -Code)
    python_setup_for_command/2, % python_setup_for_command(+Command, -Code)
    python_setup_powershell/1,  % python_setup_powershell(-Code)
    find_python3/1,             % find_python3(-Executable)
    find_python3/2              % find_python3(+Check, -Executable)
]).

:- use_module(library(lists)).
:- use_module(library(readutil)).
% Only find_python3 needs this; code generation works without it.
:- catch(use_module(library(process)), _, true).

%% python_setup_bash(+Scope, -Code)
%% python_setup_bash(+Scope, +Check, -Code)
%  Bash code that sets _uw_py; invoke Python afterwards as "$_uw_py".
%  Scope is `function` (inside a function body: local, returns 127 on
%  failure) or `script` (top level: exported, exits 127 on failure).
%  The finder is defined inline so functions survive `export -f`.
%  Probes read /dev/null so they cannot consume the caller's stdin.
%  py -3 is resolved to sys.executable so _uw_py is always a single command.
python_setup_bash(Scope, Code) :-
    python_setup_bash(Scope, pass, Code).

python_setup_bash(Scope, Check, Code) :-
    python_assign_bash(Scope, Assign),
    python_probe(Check, '\'\'', Probe),
    bash_quote(Probe, QuotedProbe),
    check_description(Check, Description),
    format(atom(Message),
           'Error: no working Python 3~w found (tried python3, python, py -3)',
           [Description]),
    bash_quote(Message, QuotedMessage),
    format(atom(Code), '_uw_find_python() {
    local cand out
    local -x PYTHON_MANAGER_AUTOMATIC_INSTALL=false
    while IFS= read -r cand; do
        if [[ "$cand" == "py -3" ]]; then
            cand="$(PYTHONIOENCODING=utf-8 py -3 -c "import sys; print(sys.executable)" </dev/null 2>/dev/null)" || cand=""
            cand=${cand%$\'\\r\'}
            if [[ -n "$cand" ]] && type -P cygpath >/dev/null; then
                cand="$(cygpath -u "$cand")" || cand=""
            fi
        fi
        if [[ -n "$cand" ]] && out="$("$cand" -c ~w </dev/null 2>/dev/null)" && [[ "$out" == *uw-python3 ]]; then
            printf "%s\\n" "$cand"
            return 0
        fi
    done <<< "$(type -P python3 || :; type -P python || :; type -ap python3 python || :; echo "py -3")"
    printf "%s\\n" ~w >&2
    return 127
}
~w', [QuotedProbe, QuotedMessage, Assign]).

%% python_probe(+Check, +Suffix, -Probe)
%  Python code that runs Check, then writes uw-python<major version> followed
%  by the Python expression Suffix.  The marker is computed, so a program that
%  only echoes its arguments does not produce it.  No double quotes: see above.
python_probe(Check, Suffix, Probe) :-
    format(atom(Probe),
           'import sys; ~w; sys.stdout.write(\'uw-python\' + str(sys.version_info[0]) + ~w)',
           [Check, Suffix]).

%% bash_quote(+Text, -Quoted)
%  Quoted is a single bash word whose value is exactly Text.
bash_quote(Text, Quoted) :-
    atomic_list_concat(Parts, '\'', Text),
    atomic_list_concat(Parts, '\'\\\'\'', Escaped),
    format(atom(Quoted), '\'~w\'', [Escaped]).

check_description(pass, '') :- !.
check_description(Check, Description) :-
    format(atom(Description), ' that can run "~w"', [Check]).

python_assign_bash(function, 'local _uw_py
_uw_py="$(_uw_find_python)" || return 127
').
python_assign_bash(script, '_uw_py="$(_uw_find_python)" || exit 127
export _uw_py
').

%% python_setup_for_command(+Command, -Code)
%  Script-level setup if Command uses $_uw_py, otherwise empty, so that
%  pipelines without Python stages do not require Python.
python_setup_for_command(Command, Code) :-
    (   sub_string(Command, _, _, _, "$_uw_py")
    ->  python_setup_bash(script, Code)
    ;   Code = ''
    ).

%% python_setup_powershell(-Code)
%  PowerShell code that sets $uwPy and $uwPyArgs; invoke Python afterwards as
%  & $uwPy @uwPyArgs.  Piping the probe makes PowerShell raise an error for
%  extensionless files (such as Cygwin's python3) instead of opening them.
python_setup_powershell('    $uwPy = $null
    $uwPyArgs = @()
    $py3 = @(Get-Command python3 -All -CommandType Application -ErrorAction SilentlyContinue)
    $py = @(Get-Command python -All -CommandType Application -ErrorAction SilentlyContinue)
    $launcher = @(Get-Command py -All -CommandType Application -ErrorAction SilentlyContinue)
    $autoInstall = $env:PYTHON_MANAGER_AUTOMATIC_INSTALL
    $env:PYTHON_MANAGER_AUTOMATIC_INSTALL = "false"
    try {
        foreach ($cand in (@($py3 | Select-Object -First 1) + @($py | Select-Object -First 1) + $py3 + $py + $launcher)) {
            $candArgs = @(if ($cand.Name -in "py", "py.exe") { "-3" })
            try {
                $out = & $cand.Source @candArgs -c "import sys; print(\'uw-python\' + str(sys.version_info[0]))" 2>$null | Select-Object -Last 1
                if ($LASTEXITCODE -eq 0 -and "$out" -eq "uw-python3") { $uwPy = $cand.Source; $uwPyArgs = $candArgs; break }
            } catch { }
        }
    } finally { $env:PYTHON_MANAGER_AUTOMATIC_INSTALL = $autoInstall }
    if (-not $uwPy) { throw "No working Python 3 found (tried python3, python, py -3)" }
').

%% find_python3(-Executable)
%% find_python3(+Check, -Executable)
%  Absolute path of a working Python 3 on this machine, for use as the first
%  argument of process_create/3.  Fails if there is none.
find_python3(Executable) :-
    find_python3(pass, Executable).

find_python3(Check, Executable) :-
    python_candidate(Command),
    catch(python3_executable(Command, Check, Executable), _, fail),
    !.

python_candidate(Command) :-
    member(Name, [python3, python]),
    once(on_path(Name, Command)).
python_candidate(Command) :-
    member(Name, [python3, python, py]),
    on_path(Name, Command).

on_path(Name, File) :-
    (   current_prolog_flag(windows, true)
    ->  Extensions = [exe]
    ;   Extensions = ['']
    ),
    absolute_file_name(path(Name), File,
                       [ extensions(Extensions), access(exist),
                         solutions(all), file_errors(fail) ]).

% The first probe finds the real interpreter behind Command, which may be a
% launcher.  The second runs that interpreter as the caller will: directly,
% with the environment inherited unchanged.
%
% PY_PYTHON=3 stands in for py -3: on Windows process_create/3 quotes any
% argument with punctuation, and the launcher does not recognise "-3".
python3_executable(Command, Check, Executable) :-
    run_probe(Command, Check, 'sys.executable',
              [ environment(['PY_PYTHON'='3', 'PYTHONIOENCODING'='utf-8',
                             'PYTHON_MANAGER_AUTOMATIC_INSTALL'='false']) ],
              Executable),
    Executable \== '',
    exists_file(Executable),
    run_probe(Executable, Check, '\'\'', [], '').

%% run_probe(+Command, +Check, +Suffix, +Options, -Value)
%  Value is what the probe wrote after the marker.
run_probe(Command, Check, Suffix, Options, Value) :-
    python_probe(Check, Suffix, Probe),
    setup_call_cleanup(
        process_create(Command, ['-c', Probe],
                       [ stdin(null), stdout(pipe(Out)), stderr(null), process(Pid)
                       | Options ]),
        ( set_stream(Out, encoding(utf8)), read_string(Out, _, Raw) ),
        ( close(Out), process_wait(Pid, Status) )),
    Status == exit(0),
    strip_line_ending(Raw, Text),
    atom_concat('uw-python3', Value, Text).

% Only the line ending: spaces are significant in paths.
strip_line_ending(Raw, Atom) :-
    split_string(Raw, "", "\r\n", [Line]),
    atom_string(Atom, Line).
