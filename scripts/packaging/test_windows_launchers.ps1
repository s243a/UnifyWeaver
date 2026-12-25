# Run with powershell.exe and pwsh from the checkout. Requires native SWI.
# -Archive also tests a tar.gz made by scripts/build_default_archive.sh, unpacked.
param([string]$Swipl = $env:SWIPL_CMD, [string]$Archive)
$ErrorActionPreference = 'Stop'
if (!$Swipl) { $Swipl = (Get-Command swipl.exe -CommandType Application).Source }
$bin = Join-Path $PSScriptRoot '..\..\bin'
$root = Join-Path ([IO.Path]::GetTempPath()) ("uw test ! (1) " + [guid]::NewGuid())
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
main :- getenv('UW_TEST_EXIT', argc), !,
    current_prolog_flag(argv, Argv), length(Argv, N), halt(N).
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
    # doctor, an empty argument and x: three arguments, two when 5.1 drops one.
    $env:UW_TEST_EXIT = 'argc'
    Set-Content "$root\args.cmd" "@call `"$bin\uw.cmd`" doctor `"`" x`r`n@exit /b %ERRORLEVEL%"
    & "$root\args.cmd"
    Assert-UwExit 3 'CMD empty argument'
    & "$bin\uw.ps1" doctor '' x
    $count = if ($PSVersionTable.PSVersion -ge [version]'7.3') { 3 } else { 2 }
    Assert-UwExit $count 'PowerShell empty argument'
    # Error paths echo these parenthesized paths from inside ( ) blocks.
    $env:SWIPL_CMD = "$root\missing.exe"
    & "$bin\uw.cmd" doctor
    Assert-UwExit 2 'CMD missing SWIPL_CMD'
    $env:SWIPL_CMD = $Swipl
    $env:UNIFYWEAVER_ROOT = "$root\nowhere"
    & "$bin\uw.cmd" doctor
    Assert-UwExit 1 'CMD missing package root'
    $env:UNIFYWEAVER_ROOT = $root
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
    # Real compiles from a project folder through both launchers, which find
    # their own package root.
    $env:UNIFYWEAVER_ROOT = $null
    $packages = @($bin)
    if ($Archive) {
        $Archive = (Resolve-Path -LiteralPath $Archive).Path
        $unpacked = New-Item -ItemType Directory -Path "$root\unpacked" -Force
        & "$env:SystemRoot\System32\tar.exe" -xzf $Archive -C $unpacked
        Assert-UwExit 0 'Unpack archive'
        $packages += "$unpacked\unifyweaver\bin"
    }
    $env:SWIPL_CMD = $Swipl
    $proj = New-Item -ItemType Directory -Path "$root\project" -Force
    Set-Content "$proj\returns.pl" "parent(a, b).`n:- initialization(true)."
    Set-Content "$proj\halts.pl" "parent(a, b).`n:- initialization(main).`nmain :- halt(0)."
    Set-Content "$proj\broken.pl" "parent(a, b).`nparent(b c)."
    Push-Location $proj
    try {
        foreach ($uw in $packages | ForEach-Object { "$_\uw.ps1"; "$_\uw.cmd" }) {
            & $uw compile --target bash --output 'out 1' returns.pl parent/2
            Assert-UwExit 0 "$uw compile"
            if (!(Test-Path 'out 1\parent.sh')) { throw "$uw wrote no output" }
            Remove-Item 'out 1' -Recurse
            foreach ($file in 'halts.pl','broken.pl') {
                & $uw compile --target bash --output bad $file parent/2
                Assert-UwExit 1 "$uw $file"
                if (Test-Path bad) { throw "$uw $file wrote output" }
            }
        }
        $running = 1..2 | ForEach-Object {
            $child = Start-Process "$bin\uw.cmd" "compile --target bash --output both$_ returns.pl parent/2" -PassThru -NoNewWindow
            [void]$child.Handle # keeps ExitCode readable after exit
            $child
        }
        foreach ($child in $running) {
            $child.WaitForExit()
            if ($child.ExitCode -ne 0) { throw "Concurrent compile exited $($child.ExitCode)" }
        }
        if (!(Test-Path both1\parent.sh) -or !(Test-Path both2\parent.sh)) { throw 'Concurrent output missing' }
    } finally { Pop-Location }
    Write-Output "PASS Windows launcher regression checks, archive tested: $([bool]$Archive) (PowerShell $($PSVersionTable.PSVersion), $(& $Swipl --version))"
} finally {
    foreach ($name in $saved.Keys) {
        [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
    }
    if (Test-Path -LiteralPath $root) { Remove-Item -LiteralPath $root -Recurse -Force }
}
