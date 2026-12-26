# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2025 John William Creighton (@s243a)
#
# Optional PowerShell shim for packaged UnifyWeaver.
# Windows PowerShell 5.1 drops empty native arguments. Use uw.cmd or modern
# PowerShell 7 with standard native argument passing when empty strings matter.
# Intended for Windows PowerShell 5.1 and PowerShell 7+ without extra modules.
# Does NOT source .unifyweaver.conf. Does NOT load init.pl.
# Invalid SWIPL_CMD is an error (exit 2) with no silent fallback.
#
# Usage:
#   pwsh ./bin/uw.ps1 doctor
#   powershell -File .\bin\uw.ps1 compile --target bash ...

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Write-UwError {
    param([Parameter(Mandatory = $true)][string]$Message)
    [Console]::Error.WriteLine("error: $Message")
}

# Resolve package root from this script location, unless UNIFYWEAVER_ROOT is set.
if (-not [string]::IsNullOrEmpty($env:UNIFYWEAVER_ROOT)) {
    $Root = $env:UNIFYWEAVER_ROOT
} else {
    $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    $Root = (Resolve-Path (Join-Path $ScriptDir '..')).Path
}

$Entry = Join-Path $Root 'src\unifyweaver\cli\uw_main.pl'
$InitPl = Join-Path $Root 'init.pl'

if (-not (Test-Path -LiteralPath $Entry)) {
    Write-UwError "CLI entry not found at $Entry"
    exit 1
}
if (-not (Test-Path -LiteralPath $InitPl)) {
    Write-UwError "init.pl missing under package root: $Root"
    exit 1
}

# SWI discovery: SWIPL_CMD first (invalid = error), then PATH, then common installs.
$Swipl = $null
$SwiplSource = $null

if (-not [string]::IsNullOrEmpty($env:SWIPL_CMD)) {
    if (Test-Path -LiteralPath $env:SWIPL_CMD -PathType Container) {
        Write-UwError "SWIPL_CMD is a directory, not an executable: $($env:SWIPL_CMD)"
        exit 2
    }
    if (-not (Test-Path -LiteralPath $env:SWIPL_CMD -PathType Leaf)) {
        Write-UwError "SWIPL_CMD is set but not found: $($env:SWIPL_CMD)"
        exit 2
    }
    $Swipl = $env:SWIPL_CMD
    $SwiplSource = 'SWIPL_CMD'
} else {
    # Application only — ignore PowerShell aliases/functions named swipl.
    $cmd = Get-Command swipl.exe -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($null -ne $cmd) {
        $Swipl = $cmd.Source
        $SwiplSource = 'PATH'
    }
}

if ([string]::IsNullOrEmpty($Swipl)) {
    $candidates = New-Object System.Collections.Generic.List[object]
    if (-not [string]::IsNullOrEmpty($env:ProgramFiles)) {
        [void]$candidates.Add(@{
            Path = (Join-Path $env:ProgramFiles 'swipl\bin\swipl.exe')
            Source = 'ProgramFiles'
        })
    }
    $programFilesX86 = [Environment]::GetEnvironmentVariable('ProgramFiles(x86)')
    if (-not [string]::IsNullOrEmpty($programFilesX86)) {
        [void]$candidates.Add(@{
            Path = (Join-Path $programFilesX86 'swipl\bin\swipl.exe')
            Source = 'ProgramFiles(x86)'
        })
    }
    if (-not [string]::IsNullOrEmpty($env:LOCALAPPDATA)) {
        [void]$candidates.Add(@{
            Path = (Join-Path $env:LOCALAPPDATA 'Programs\swipl\bin\swipl.exe')
            Source = 'LocalAppData'
        })
    }
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c.Path) {
            $Swipl = $c.Path
            $SwiplSource = $c.Source
            break
        }
    }
}

if ([string]::IsNullOrEmpty($Swipl)) {
    Write-UwError 'SWI-Prolog (swipl) not found. Install SWI-Prolog 9.x, or set SWIPL_CMD to an absolute swipl path.'
    exit 2
}

# Only a native executable can supply the process status. A .ps1 leaf, for
# example, can return without ever updating the caller's LASTEXITCODE.
if ([IO.Path]::GetExtension($Swipl) -ne '.exe') {
    Write-UwError "Failed to launch SWI-Prolog at $Swipl (expected a native .exe)"
    exit 2
}

# Native exit codes are data, even if the caller treats them as exceptions.
# This preference assignment is local to the script.
$PSNativeCommandUseErrorActionPreference = $false
# Fixed quiet entry; never loads init.pl.
$swiplArgs = @('-q', '-s', $Entry, '--') + $args
# The child reads these variables. A script shares its caller's environment, so
# put the caller's values back: a later uw from another folder would otherwise
# run this package.
$childEnv = @{ UNIFYWEAVER_ROOT = $Root; UW_RESOLVED_SWIPL = $Swipl; UW_SWIPL_SOURCE = $SwiplSource }
$callerEnv = @{}
foreach ($name in $childEnv.Keys) { $callerEnv[$name] = [Environment]::GetEnvironmentVariable($name) }
try {
    foreach ($name in $childEnv.Keys) { Set-Item "Env:$name" $childEnv[$name] }
    $global:LASTEXITCODE = $null
    & $Swipl @swiplArgs
    if ($null -eq $global:LASTEXITCODE) {
        Write-UwError "Failed to launch SWI-Prolog at $Swipl"
        exit 2
    }
    exit $global:LASTEXITCODE
} catch {
    Write-UwError "Failed to launch SWI-Prolog at $Swipl`: $($_.Exception.Message)"
    exit 2
} finally {
    foreach ($name in $callerEnv.Keys) {
        if ($null -eq $callerEnv[$name]) { Remove-Item "Env:$name" -ErrorAction SilentlyContinue }
        else { Set-Item "Env:$name" $callerEnv[$name] }
    }
}
