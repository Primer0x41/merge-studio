@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"

:: ============================================================================
:: MergeStudio - Windows Double-Click Launcher
:: ============================================================================
:: Optional persistent arguments for double-click launches.
:: Leave blank to load settings from .env (or use default ./outputs & ./.runtime).
::
:: Examples:
::   set "COMMANDLINE_ARGS=-ModelRoots "D:\Models\Checkpoints""
::   set "COMMANDLINE_ARGS=-ModelRoots "D:\Models\A;D:\Models\B" -OutputDir "D:\Outputs""
::   set "COMMANDLINE_ARGS=-ModelRoots "D:\Models\Checkpoints" -ComfyUrl "http://127.0.0.1:8188""
::   set "COMMANDLINE_ARGS=-ModelRoots "D:\Models\Checkpoints" -Port 5173 -NoBrowser"
::   set "COMMANDLINE_ARGS=-UsePip -ModelRoots "D:\Models\Checkpoints""
::   set "COMMANDLINE_ARGS=-Python "C:\Python312\python.exe" -NoVenv"
::
:: Python Runtime:
::   MergeStudio automatically uses 'uv' when installed, or falls back to
::   system Python 3.12+ (venv + pip). Pass -UsePip, -Python, -NoVenv,
::   -CpuOnly, or -TorchIndexUrl to override.
::
:: Arguments passed directly via terminal or a Windows Shortcut Target field
:: are combined with COMMANDLINE_ARGS and override any matching flags above.
:: ============================================================================
set "COMMANDLINE_ARGS="

:: Pass raw argument strings safely through environment variables so spaces,
:: quotes, and Windows paths are preserved without batch escaping glitches.
set "MERGESTUDIO_LAUNCHER_CFG_ARGS=%COMMANDLINE_ARGS%"
set "MERGESTUDIO_LAUNCHER_CLI_ARGS=%*"

:: Check prerequisites early for clear feedback if launched by double-click
where powershell >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Windows PowerShell was not found on PATH.
    echo         Please ensure Windows PowerShell is installed and available.
    echo.
    pause
    exit /b 1
)

:: Accept either 'uv', a Python launcher/executable on PATH, an existing venv,
:: a MERGESTUDIO_PYTHON override, a repo-root .env file, or launcher flags
:: (start-dev.ps1 validates Python 3.12+ and skips Windows Store stubs).
set "HAS_PY_RUNTIME=0"
where uv >nul 2>&1 && set "HAS_PY_RUNTIME=1"
if "%HAS_PY_RUNTIME%"=="0" ( where py >nul 2>&1 && set "HAS_PY_RUNTIME=1" )
if "%HAS_PY_RUNTIME%"=="0" ( where python >nul 2>&1 && set "HAS_PY_RUNTIME=1" )
if "%HAS_PY_RUNTIME%"=="0" ( where python3 >nul 2>&1 && set "HAS_PY_RUNTIME=1" )
if "%HAS_PY_RUNTIME%"=="0" if defined MERGESTUDIO_PYTHON set "HAS_PY_RUNTIME=1"
if "%HAS_PY_RUNTIME%"=="0" if exist "%~dp0.env" set "HAS_PY_RUNTIME=1"
if "%HAS_PY_RUNTIME%"=="0" if exist "%~dp0backend\.venv\Scripts\python.exe" set "HAS_PY_RUNTIME=1"
if "%HAS_PY_RUNTIME%"=="0" if defined MERGESTUDIO_LAUNCHER_CFG_ARGS set "HAS_PY_RUNTIME=1"
if "%HAS_PY_RUNTIME%"=="0" if defined MERGESTUDIO_LAUNCHER_CLI_ARGS set "HAS_PY_RUNTIME=1"

if "%HAS_PY_RUNTIME%"=="0" (
    echo [ERROR] Neither 'uv' nor Python 3.12+ was found on PATH.
    echo         Install ONE of the following:
    echo.
    echo         Option 1 ^(Recommended - fastest setup^): Install 'uv'
    echo           powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    echo           https://docs.astral.sh/uv/getting-started/installation/
    echo.
    echo         Option 2 ^(Standard Python^): Install Python 3.12+
    echo           winget install Python.Python.3.12
    echo           https://www.python.org/downloads/  ^(check "Add python.exe to PATH"^)
    echo.
    echo         After installing, reopen this launcher.
    echo.
    pause
    exit /b 1
)

where node >nul 2>&1
if errorlevel 1 (
    echo [ERROR] 'node' ^(Node.js^) was not found on PATH.
    echo         Install Node.js LTS from: https://nodejs.org/
    echo         Or run: winget install OpenJS.NodeJS.LTS
    echo         After installing, reopen this launcher.
    echo.
    pause
    exit /b 1
)

where npm >nul 2>&1
if errorlevel 1 (
    echo [ERROR] 'npm' was not found on PATH.
    echo         Install Node.js LTS ^(includes npm^) from: https://nodejs.org/
    echo         Or run: winget install OpenJS.NodeJS.LTS
    echo         After installing, reopen this launcher.
    echo.
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start-dev.ps1"
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] MergeStudio exited with error code %EXIT_CODE%.
    echo         Review the messages above for details.
    echo.
    pause
    exit /b %EXIT_CODE%
)

endlocal
exit /b 0
