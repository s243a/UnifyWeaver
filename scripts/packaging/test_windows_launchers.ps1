# Run with powershell.exe and pwsh from the checkout. Requires native SWI.
# -Archive also tests a tar.gz made by scripts/build_default_archive.sh, unpacked.
param([string]$Swipl = $env:SWIPL_CMD, [string]$Archive)
$ErrorActionPreference = 'Stop'
if (!$Swipl) { $Swipl = (Get-Command swipl.exe -CommandType Application).Source }
$bin = Join-Path $PSScriptRoot '..\..\bin'
$root = Join-Path ([IO.Path]::GetTempPath()) ("uw test ! (1) " + [guid]::NewGuid())
$saved = @{}
foreach ($name in 'UNIFYWEAVER_ROOT','SWIPL_CMD','UW_RESOLVED_SWIPL','UW_SWIPL_SOURCE','UW_TEST_EXIT',
    'PATH','ProgramFiles','ProgramFiles(x86)','LOCALAPPDATA') {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name)
}
# Every check is logged and the run goes on, so one log shows all failures.
$script:failures = 0
function Assert-Uw([bool]$Ok, [string]$Context) {
    if (!$Ok) { $script:failures++ }
    Write-Output "$(if ($Ok) { 'ok  ' } else { 'FAIL' }) $Context"
}
function Assert-UwExit([int]$Expected, [string]$Context) {
    $got = $global:LASTEXITCODE
    Assert-Uw ($got -eq $Expected) "$Context (exit $got, expected $Expected)"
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
    # No SWI anywhere the launchers look.
    $env:SWIPL_CMD = $null
    $env:PATH = "$env:SystemRoot\System32"
    foreach ($name in 'ProgramFiles','ProgramFiles(x86)','LOCALAPPDATA') {
        [Environment]::SetEnvironmentVariable($name, $root)
    }
    & "$bin\uw.ps1" doctor
    Assert-UwExit 2 'PowerShell without SWI'
    # Windows gives every new cmd.exe the real ProgramFiles again, so run a copy
    # of uw.cmd that looks in folders that don't exist.
    Set-Content "$root\noswi.cmd" (Get-Content -Raw "$bin\uw.cmd").Replace('\swipl\bin\', '\no-swipl\bin\')
    & "$root\noswi.cmd" doctor
    Assert-UwExit 2 'CMD without SWI'
    foreach ($name in 'PATH','ProgramFiles','ProgramFiles(x86)','LOCALAPPDATA') {
        [Environment]::SetEnvironmentVariable($name, $saved[$name])
    }
    $env:SWIPL_CMD = "$root\noop.ps1"
    Set-Content $env:SWIPL_CMD 'Set-Content "$env:UNIFYWEAVER_ROOT\ran" "unexpected"'
    foreach ($stale in $null,0,7) {
        $global:LASTEXITCODE = $stale
        & "$bin\uw.ps1" doctor
        Assert-UwExit 2 "PowerShell stale=$stale"
        Assert-Uw (!(Test-Path "$root\ran")) 'Non-native SWIPL_CMD not executed'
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
            Assert-Uw (Test-Path 'out 1\parent.sh') "$uw wrote output"
            Assert-Uw (!$env:UNIFYWEAVER_ROOT) "$uw left UNIFYWEAVER_ROOT unset"
            Remove-Item 'out 1' -Recurse -ErrorAction SilentlyContinue
            foreach ($file in 'halts.pl','broken.pl') {
                & $uw compile --target bash --output bad $file parent/2
                Assert-UwExit 1 "$uw $file"
                Assert-Uw (!(Test-Path bad)) "$uw $file wrote no output"
            }
            & $uw compile --target go --output bad returns.pl parent/2
            Assert-UwExit 1 "$uw target other than bash"
            Assert-Uw (!(Test-Path bad)) "$uw target other than bash wrote no output"
        }
        if ($Archive) {
            $package = "$unpacked\unifyweaver"
            # targets fails unless it runs from the archive: a checkout has no list.
            foreach ($uw in "$package\bin\uw.ps1","$package\bin\uw.cmd") {
                foreach ($command in 'targets','doctor') {
                    & $uw $command
                    Assert-UwExit 0 "$uw $command"
                }
            }
            # A target that was left out is unavailable, not a missing-file error.
            Set-Content "$root\load_go.pl" @'
:- initialization(main, main).
main :-
    current_prolog_flag(argv, Argv), last(Argv, Registry),
    use_module(Registry),
    catch((target_registry:ensure_target_available(go), Exit = 0), Error, true),
    (   nonvar(Exit) -> true
    ;   Error = error(target_unavailable(go), _) -> Exit = 3
    ;   print_message(error, Error), Exit = 1
    ),
    halt(Exit).
'@
            $meta = Get-Content -Raw "$package\packaging\archive_metadata.json" | ConvertFrom-Json
            $expected = if ($meta.selected_targets -contains 'go') { 0 } else { 3 }
            $registry = "$package\src\unifyweaver\core\target_registry.pl".Replace('\', '/')
            & $Swipl "$root\load_go.pl" -- $registry
            Assert-UwExit $expected "Load go from the $($meta.mode) archive"
        }
        $running = 1..2 | ForEach-Object {
            $child = Start-Process "$bin\uw.cmd" "compile --target bash --output both$_ returns.pl parent/2" -PassThru -NoNewWindow
            [void]$child.Handle # keeps ExitCode readable after exit
            $child
        }
        foreach ($child in $running) {
            $child.WaitForExit()
            Assert-Uw ($child.ExitCode -eq 0) "Concurrent compile (exit $($child.ExitCode))"
        }
        Assert-Uw ((Test-Path both1\parent.sh) -and (Test-Path both2\parent.sh)) 'Concurrent output'
    } finally { Pop-Location }
    if ($script:failures) { throw "$script:failures launcher checks failed" }
    Write-Output "PASS Windows launcher regression checks, archive tested: $([bool]$Archive) (PowerShell $($PSVersionTable.PSVersion), $(& $Swipl --version))"
} finally {
    foreach ($name in $saved.Keys) {
        [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
    }
    if (Test-Path -LiteralPath $root) { Remove-Item -LiteralPath $root -Recurse -Force }
}
