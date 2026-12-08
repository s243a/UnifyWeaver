:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% python_finder.pl - Locate a working Python 3, including on Windows
%
% On Windows `python3` is usually the Microsoft Store app-execution alias:
% it is on PATH but exits non-zero without running anything.  So finding the
% name is not enough; each candidate is run and must report Python 3.
%
% Candidates, in order:
%   python3  keeps existing behaviour wherever python3 already works
%   python   python.org installs and venvs on Windows (may be Python 2
%            elsewhere, hence the version check)
%   py       Windows launcher, present even when Python is not on PATH.
%            Resolved to sys.executable so callers get a single command.
%
% Generated scripts probe on the machine that runs them, not the machine
% that generated them.

:- module(python_finder, [
    python_setup_bash/2,        % python_setup_bash(+Scope, -Code)
    python_setup_for_command/2, % python_setup_for_command(+Command, -Code)
    python_setup_powershell/1,  % python_setup_powershell(-Code)
    find_python3/1              % find_python3(-Executable)
]).

:- use_module(library(readutil)).
% Only find_python3/1 needs this; code generation works without it.
:- catch(use_module(library(process)), _, true).

%% python_setup_bash(+Scope, -Code)
%  Bash code that sets _uw_py; invoke Python afterwards as "$_uw_py".
%  Scope is `function` (inside a function body: local, returns 127 on
%  failure) or `script` (top level: exported, exits 127 on failure).
%  The finder is defined inline so functions survive `export -f`.
%  Probes read /dev/null so they cannot consume the caller's stdin.
python_setup_bash(Scope, Code) :-
    python_finder_bash(Finder),
    python_assign_bash(Scope, Assign),
    atom_concat(Finder, Assign, Code).

python_finder_bash('_uw_find_python() {
    local cand
    for cand in python3 python py; do
        if [[ "$cand" == py ]]; then
            cand="$(py -c "import sys; print(sys.executable)" </dev/null 2>/dev/null | tr -d "\\r")" || cand=""
        fi
        if [[ -n "$cand" ]] && "$cand" -c "import sys; sys.exit(sys.version_info[0] != 3)" </dev/null >/dev/null 2>&1; then
            printf "%s\\n" "$cand"
            return 0
        fi
    done
    echo "Error: no working Python 3 found (tried python3, python, py)" >&2
    return 127
}
').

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
%  PowerShell code that sets $uwPy; invoke Python afterwards as & $uwPy.
%  All PATH matches are tried: an extensionless Cygwin `python3` can shadow a
%  usable python.exe.  Piping the probe makes PowerShell raise an error for
%  such files instead of opening them.
python_setup_powershell('    $uwPy = $null
    foreach ($cand in (Get-Command python3, python, py -All -CommandType Application -ErrorAction SilentlyContinue)) {
        try {
            $exe = & $cand.Source -c "import sys; print(sys.executable if sys.version_info[0] == 3 else str())" 2>$null | Select-Object -Last 1
            if ($LASTEXITCODE -eq 0 -and $exe) { $uwPy = $cand.Source; break }
        } catch { }
    }
    if (-not $uwPy) { throw "No working Python 3 found (tried python3, python, py)" }
').

%% find_python3(-Executable)
%  Absolute path of a working Python 3 on this machine, for use as the first
%  argument of process_create/3.  Fails if there is none.
find_python3(Executable) :-
    member(Name, [python3, python, py]),
    catch(python3_executable(path(Name), Executable), _, fail),
    !.

python3_executable(Command, Executable) :-
    Probe = 'import sys; print(sys.executable if sys.version_info[0] == 3 else str())',
    setup_call_cleanup(
        process_create(Command, ['-c', Probe],
                       [stdin(null), stdout(pipe(Out)), stderr(null), process(Pid)]),
        read_string(Out, _, Raw),
        ( close(Out), process_wait(Pid, Status) )),
    Status == exit(0),
    normalize_space(atom(Executable), Raw),
    Executable \== ''.
