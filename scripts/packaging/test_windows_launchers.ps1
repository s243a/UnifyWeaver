# Run with powershell.exe and pwsh from the checkout. Requires native SWI.
param([string]$Swipl = $env:SWIPL_CMD)
$ErrorActionPreference = 'Stop'
if (!$Swipl) { $Swipl = (Get-Command swipl.exe -CommandType Application).Source }
$bin = Join-Path $PSScriptRoot '..\..\bin'
$root = Join-Path ([IO.Path]::GetTempPath()) ("uw test ! " + [guid]::NewGuid())
$saved = @{}
foreach ($name in 'UNIFYWEAVER_ROOT','SWIPL_CMD','UW_RESOLVED_SWIPL','UW_SWIPL_SOURCE','UW_TEST_EXIT') {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name)
}
function Assert-UwExit([int]$Expected, [string]$Context) {
    if ($global:LASTEXITCODE -ne $Expected) {
        throw "$Context expected $Expected, got $global:LASTEXITCODE"
    }
}
try {
    $cli = New-Item -ItemType Directory -Path "$root\src\unifyweaver\cli" -Force
    Set-Content "$root\init.pl" '% fixture'
    Set-Content "$cli\uw_main.pl" @'
:- initialization(main, main).
main :- getenv('UW_TEST_EXIT', A), atom_number(A, N), halt(N).
'@
    $env:UNIFYWEAVER_ROOT = $root
    $env:SWIPL_CMD = $Swipl
    foreach ($preference in $false,$true) {
        $PSNativeCommandUseErrorActionPreference = $preference
        foreach ($code in 0,1,2,3) {
            $env:UW_TEST_EXIT = "$code"
            & "$bin\uw.ps1" doctor
            Assert-UwExit $code "PowerShell preference=$preference"
        }
    }
    $PSNativeCommandUseErrorActionPreference = $false
    foreach ($code in 0,1,2,3,32,9009) {
        $env:UW_TEST_EXIT = "$code"
        & "$bin\uw.cmd" doctor
        Assert-UwExit $code 'CMD child exit'
    }
    $env:SWIPL_CMD = "$root\noop.ps1"
    Set-Content $env:SWIPL_CMD 'Set-Content "$env:UNIFYWEAVER_ROOT\ran" "unexpected"'
    foreach ($stale in $null,0,7) {
        $global:LASTEXITCODE = $stale
        & "$bin\uw.ps1" doctor
        Assert-UwExit 2 "PowerShell stale=$stale"
        if (Test-Path "$root\ran") { throw 'Executed a non-native SWIPL_CMD' }
    }
    $env:SWIPL_CMD = $root
    & "$bin\uw.cmd" doctor
    Assert-UwExit 2 'CMD directory'
    $env:SWIPL_CMD = "$root\locked.exe"
    Copy-Item -LiteralPath $Swipl -Destination $env:SWIPL_CMD
    $lock = [IO.File]::Open($env:SWIPL_CMD, 'Open', 'Read', 'None')
    try {
        & "$bin\uw.cmd" doctor
        Assert-UwExit 2 'CMD locked executable'
    } finally { $lock.Dispose() }
    Write-Output 'PASS Windows launcher regression checks'
} finally {
    foreach ($name in $saved.Keys) {
        [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
    }
    if (Test-Path -LiteralPath $root) { Remove-Item -LiteralPath $root -Recurse -Force }
}
