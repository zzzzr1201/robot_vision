@echo off
rem =====================================================================
rem  env_check.cmd -- run tools\env_check.ps1 without changing the
rem  machine-wide PowerShell execution policy.
rem
rem  WHY: this box has policy = Restricted, so running the .ps1 directly
rem  fails with "cannot be loaded because running scripts is disabled on
rem  this system".  A Restricted policy cannot be relaxed per-file, the
rem  only clean fix is to start ONE powershell.exe with
rem  -ExecutionPolicy Bypass.  Nothing on disk / in the registry changes:
rem  the setting applies to that single process only.
rem
rem  USAGE
rem      tools\env_check.cmd                    default, -Port COM4
rem      tools\env_check.cmd -Port COM5
rem      tools\env_check.cmd -ArduinoCliPath D:\arduino-cli\arduino-cli.exe
rem      tools\env_check.cmd --pause           keep the window open
rem                                            (use it when double-clicking)
rem
rem  EXIT CODE: whatever env_check.ps1 returned (0 = all pass, 1 = a check failed)
rem
rem  NOTE 1  keep this file ASCII-only.  cmd.exe reads .cmd in the OEM code
rem          page (936 on this box), so Chinese inside a .cmd file turns into
rem          garbage.  Chinese belongs in env_check.ps1 (UTF-8 with BOM).
rem  NOTE 2  %~dp0 is captured into HERE before any SHIFT: SHIFT rotates %0
rem          as well, and re-evaluating %~dp0 after it produced
rem          "\\.\env_check.ps1" during development (seen, not guessed).
rem =====================================================================
setlocal EnableExtensions

rem  Capture the script directory + project root BEFORE parsing arguments.
set "HERE=%~dp0"
set "ROOT=%~dp0.."

rem  PS 5.1 writes redirected output in the console code page; 65001 makes
rem  pipes / files UTF-8 instead of GBK garbage.
chcp 65001 >nul 2>&1

rem  The script prints its "next step" commands relative to the project root,
rem  so always run from the project root (one level above tools\).
cd /d "%ROOT%"

set "PAUSE_AT_END=0"
set "PSARGS="
:parse_args
if "%~1"=="" goto run
if /i "%~1"=="--pause" (
    set "PAUSE_AT_END=1"
) else (
    set PSARGS=%PSARGS% "%~1"
)
shift
goto parse_args

:run
echo === tools\env_check.cmd  (ExecutionPolicy Bypass, this process only) ===
powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%HERE%env_check.ps1"%PSARGS%
set "RC=%ERRORLEVEL%"
echo.
echo === exit code: %RC%  (0 = environment OK, 1 = some check failed) ===
if "%PAUSE_AT_END%"=="1" pause
endlocal & exit /b %RC%
