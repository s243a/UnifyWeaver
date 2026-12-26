@echo off
setlocal EnableExtensions DisableDelayedExpansion

REM SPDX-License-Identifier: MIT OR Apache-2.0
REM Copyright (c) 2025 John William Creighton (@s243a)
REM
REM Optional native-Windows shim for packaged UnifyWeaver.
REM Uses inbox Windows PowerShell for Process.Start and exact child exit codes.
REM Does NOT source .unifyweaver.conf. Invalid SWIPL_CMD is an error (no silent fallback).
REM Delayed expansion is OFF so literal ! in paths/arguments survives.

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"

if defined UNIFYWEAVER_ROOT (
  set "ROOT=%UNIFYWEAVER_ROOT%"
) else (
  for %%I in ("%SCRIPT_DIR%\..") do set "ROOT=%%~fI"
)

set "UNIFYWEAVER_ROOT=%ROOT%"
set "ENTRY=%ROOT%\src\unifyweaver\cli\uw_main.pl"

set "SWIPL_SOURCE="
if defined SWIPL_CMD (
  set "SWIPL=%SWIPL_CMD%"
  set "SWIPL_SOURCE=SWIPL_CMD"
) else (
  set "SWIPL="
  where swipl.exe >nul 2>nul
  if not errorlevel 1 (
    for /f "delims=" %%S in ('where swipl.exe') do (
      if not defined SWIPL set "SWIPL=%%S"
    )
    set "SWIPL_SOURCE=PATH"
  )
)

if not defined SWIPL (
  REM Common native Windows install locations (same idea as start_unifyweaver_windows.bat)
  if exist "%ProgramFiles%\swipl\bin\swipl.exe" (
    set "SWIPL=%ProgramFiles%\swipl\bin\swipl.exe"
    set "SWIPL_SOURCE=ProgramFiles"
  ) else if exist "%ProgramFiles(x86)%\swipl\bin\swipl.exe" (
    set "SWIPL=%ProgramFiles(x86)%\swipl\bin\swipl.exe"
    set "SWIPL_SOURCE=ProgramFiles(x86)"
  ) else if exist "%LocalAppData%\Programs\swipl\bin\swipl.exe" (
    set "SWIPL=%LocalAppData%\Programs\swipl\bin\swipl.exe"
    set "SWIPL_SOURCE=LocalAppData"
  )
)

set "UW_RESOLVED_SWIPL=%SWIPL%"
set "UW_SWIPL_SOURCE=%SWIPL_SOURCE%"

REM CMD alone cannot distinguish CreateProcess errors from identical child
REM exit codes, and "exit /b N" inside nested ( ) can reach the caller as 0.
REM So every check that can fail is made here, and the last line is the only
REM exit. Pass the original argument tail as data, never as PS code.
set UW_CMD_ARGS=%*
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command ^
  "$ErrorActionPreference = 'Stop'; try {" ^
  "  if (![IO.File]::Exists($env:ENTRY)) { [Console]::Error.WriteLine('error: CLI entry not found at ' + $env:ENTRY); exit 1 };" ^
  "  if (![IO.File]::Exists($env:ROOT + '\init.pl')) { [Console]::Error.WriteLine('error: init.pl missing under package root: ' + $env:ROOT); exit 1 };" ^
  "  $exe = $env:UW_RESOLVED_SWIPL;" ^
  "  if (!$exe) { [Console]::Error.WriteLine('error: SWI-Prolog (swipl) not found. Install SWI-Prolog 9.x, or set SWIPL_CMD to an absolute swipl.exe path.'); exit 2 };" ^
  "  if ([IO.Path]::GetExtension($exe) -ne '.exe' -or ![IO.File]::Exists($exe)) { throw 'not an existing native .exe file' };" ^
  "  $info = [Diagnostics.ProcessStartInfo]::new($exe);" ^
  "  $info.UseShellExecute = $false;" ^
  "  $info.Arguments = '-q -s ' + [char]34 + $env:ENTRY + [char]34 + ' -- ' + $env:UW_CMD_ARGS;" ^
  "  $child = [Diagnostics.Process]::Start($info);" ^
  "  $child.WaitForExit(); exit $child.ExitCode" ^
  "} catch { [Console]::Error.WriteLine('error: Failed to launch SWI-Prolog at ' + $exe + ': ' + $_.Exception.Message); exit 2 }"
exit /b %ERRORLEVEL%
