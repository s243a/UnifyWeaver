:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% python_finder.pl - Locate a working Python 3, including on Windows
%
% On Windows `python3` is usually the Microsoft Store app-execution alias:
% it is on PATH but exits non-zero without running anything.  So finding the
% name is not enough; each candidate is run and must be Python 3.
%
% Candidates, in order:
%   1. the first python3 on PATH (keeps existing behaviour where it works)
%   2. the first python on PATH (python.org installs and venvs on Windows;
%      may be Python 2 elsewhere)
%   3. any later python3 or python on PATH, hidden by a broken one
%   4. the Windows launcher, py -3, present even when Python is not on PATH
%
% A Check is a Python statement the interpreter must also be able to run,
% such as 'from lxml import etree'.  It must not contain double quotes.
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
    check_description(Check, Description),
    format(atom(Code), '_uw_find_python() {
    local cand
    while IFS= read -r cand; do
        if [[ "$cand" == "py -3" ]]; then
            cand="$(PYTHONIOENCODING=utf-8 py -3 -c "import sys; print(sys.executable)" </dev/null 2>/dev/null)" || cand=""
            cand=${cand%$\'\\r\'}
        fi
        if [[ -n "$cand" ]] && "$cand" -c "import sys; sys.version_info[0] == 3 or sys.exit(1); ~w" </dev/null >/dev/null 2>&1; then
            printf "%s\\n" "$cand"
            return 0
        fi
    done <<< "$(type -P python3; type -P python; type -ap python3 python; echo "py -3")"
    echo "Error: no working Python 3~w found (tried python3, python, py -3)" >&2
    return 127
}
~w', [Check, Description, Assign]).

check_description(pass, '') :- !.
check_description(Check, Description) :-
    format(atom(Description), ' that can run \'~w\'', [Check]).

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
    foreach ($cand in (@($py3 | Select-Object -First 1) + @($py | Select-Object -First 1) + $py3 + $py + $launcher)) {
        $candArgs = @(if ($cand.Name -in "py", "py.exe") { "-3" })
        try {
            $major = & $cand.Source @candArgs -c "import sys; print(sys.version_info[0])" 2>$null | Select-Object -Last 1
            if ($LASTEXITCODE -eq 0 -and "$major" -eq "3") { $uwPy = $cand.Source; $uwPyArgs = $candArgs; break }
        } catch { }
    }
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

% PY_PYTHON=3 stands in for py -3: the launcher does not recognise -3 in the
% command line that process_create/3 builds.
python3_executable(Command, Check, Executable) :-
    format(atom(Probe),
           'import sys; sys.version_info[0] == 3 or sys.exit(1); ~w; print(sys.executable)',
           [Check]),
    setup_call_cleanup(
        process_create(Command, ['-c', Probe],
                       [ stdin(null), stdout(pipe(Out)), stderr(null), process(Pid),
                         environment(['PY_PYTHON'='3', 'PYTHONIOENCODING'='utf-8']) ]),
        ( set_stream(Out, encoding(utf8)), read_string(Out, _, Raw) ),
        ( close(Out), process_wait(Pid, Status) )),
    Status == exit(0),
    strip_line_ending(Raw, Executable),
    Executable \== ''.

% Only the line ending: spaces are significant in paths.
strip_line_ending(Raw, Atom) :-
    split_string(Raw, "", "\r\n", [Line]),
    atom_string(Atom, Line).
