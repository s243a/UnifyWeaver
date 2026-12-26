# Windows launchers

Run `uw.cmd doctor` from Command Prompt or `& .\uw.ps1 doctor` from
PowerShell in this directory. Set SWIPL_CMD to the full path of a native
swipl.exe to override discovery. A missing or unusable executable returns
2 with a diagnostic. When SWI starts, its own exit status is preserved.

Windows PowerShell 5.1 drops empty strings when forwarding arguments to
native programs. Use uw.cmd or PowerShell 7.3+ with standard native argument
passing when empty arguments matter. The CMD launcher uses the Windows
PowerShell executable included with Windows to start and wait for SWI.
