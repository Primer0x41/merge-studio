[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string[]]$ModelRoots = @(),

    [Parameter(Mandatory = $false)]
    [string]$OutputDir = "",

    [Parameter(Mandatory = $false)]
    [string]$TempDir = "",

    [Parameter(Mandatory = $false)]
    [string]$DataDir = "",

    [Parameter(Mandatory = $false)]
    [string]$ComfyUrl = "",

    [Parameter(Mandatory = $false)]
    [int]$Port = 0,

    [Parameter(Mandatory = $false)]
    [int]$BackendPort = 8000,

    [Parameter(Mandatory = $false)]
    [int]$FrontendPort = 5173,

    [Parameter(Mandatory = $false)]
    [switch]$NoBrowser,

    [Parameter(Mandatory = $false)]
    [switch]$UsePip,

    [Parameter(Mandatory = $false)]
    [string]$Python = "",

    [Parameter(Mandatory = $false)]
    [switch]$NoVenv,

    [Parameter(Mandatory = $false)]
    [switch]$CpuOnly,

    [Parameter(Mandatory = $false)]
    [string]$TorchIndexUrl = "",

    [Parameter(Mandatory = $false)]
    [Alias("h")]
    [switch]$Help,

    [Parameter(Mandatory = $false, ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BackendDir = Join-Path $RepoRoot "backend"
$FrontendDir = Join-Path $RepoRoot "frontend"
$EnvFilePath = Join-Path $RepoRoot ".env"
$DefaultCudaTorchIndex = "https://download.pytorch.org/whl/cu128"

function Show-Usage {
    @"
MergeStudio Launcher (Windows 10/11)

Usage:
  run.bat [options]
  .\scripts\start-dev.ps1 [options]

Options:
  -ModelRoots <paths>     One or more read-only checkpoint/LoRA folders.
                          Separate multiple paths with semicolons (;) or repeat the flag.
                          Quote paths containing spaces.
  -OutputDir <path>       Directory for merged output checkpoints (default: .\outputs).
  -TempDir <path>         Directory for temporary staging files (default: .\.runtime\tmp).
  -DataDir <path>         Directory for local cache & job history (default: .\.runtime\data).
  -ComfyUrl <url>         Optional ComfyUI server URL for preview grids
                          (e.g. http://127.0.0.1:8188).
  -Port <number>          Web UI port (shortcut for -FrontendPort, default: 5173).
  -FrontendPort <number>  Web UI port (default: 5173).
  -BackendPort <number>   API server port (default: 8000).
  -NoBrowser              Do not automatically open the browser when ready.

Python Runtime Options:
  -UsePip                 Use standard Python venv + pip even if uv is installed.
  -Python <path>          Explicit Python 3.12+ executable (creates backend\.venv,
                          or runs directly when combined with -NoVenv).
  -NoVenv                 Run directly in the selected/active Python environment
                          without creating backend\.venv (for Conda / shared venvs).
  -CpuOnly                Install CPU-only PyTorch wheels when bootstrapping with pip.
  -TorchIndexUrl <url>    Override the PyTorch wheel index URL for pip installs
                          (default: cu128 when an NVIDIA GPU is detected).
  -Help, --help, -h       Show this help text and exit.

Runtime Auto-Selection:
  Uses 'uv' when available on PATH (unless a pip/Python override flag is set).
  Automatically falls back to system Python 3.12+ (venv + pip) when 'uv' is absent.

Argument Precedence:
  1. Direct CLI / Windows Shortcut arguments
  2. COMMANDLINE_ARGS inside run.bat
  3. Repo-root .env file (see .env.example)
  4. Project-relative defaults (.\outputs, .\.runtime\tmp, .\.runtime\data)

Examples:
  run.bat
  run.bat -ModelRoots "D:\Models\Checkpoints"
  run.bat -ModelRoots "D:\Models\SDXL;D:\Models\LoRAs" -OutputDir "D:\Merged" -NoBrowser
  run.bat -ModelRoots "D:\My Models\Checkpoints" -ComfyUrl "http://127.0.0.1:8188"
  run.bat -UsePip -ModelRoots "D:\Models\Checkpoints"
  run.bat -Python "C:\Python312\python.exe" -NoVenv -ModelRoots "D:\Models"
  run.bat -UsePip -CpuOnly -Port 5174 -NoBrowser
"@ | Write-Host
}

function Split-RawArgString([string]$Raw) {
    $tokens = [System.Collections.Generic.List[string]]::new()
    if ([string]::IsNullOrWhiteSpace($Raw)) {
        return ,$tokens.ToArray()
    }

    $current = [System.Text.StringBuilder]::new()
    $inQuote = $false
    $quoteChar = [char]0
    $hasToken = $false

    for ($i = 0; $i -lt $Raw.Length; $i++) {
        $ch = $Raw[$i]
        if ($inQuote) {
            if ($ch -eq $quoteChar) {
                $inQuote = $false
            } else {
                [void]$current.Append($ch)
            }
            $hasToken = $true
        } elseif ($ch -eq '"' -or $ch -eq "'") {
            $inQuote = $true
            $quoteChar = $ch
            $hasToken = $true
        } elseif ([char]::IsWhiteSpace($ch)) {
            if ($hasToken) {
                $tokens.Add($current.ToString())
                [void]$current.Clear()
                $hasToken = $false
            }
        } else {
            [void]$current.Append($ch)
            $hasToken = $true
        }
    }

    if ($hasToken) {
        $tokens.Add($current.ToString())
    }
    return ,$tokens.ToArray()
}

function Parse-TokenList([string[]]$Tokens) {
    $parsed = @{}
    $i = 0
    while ($i -lt $Tokens.Count) {
        $tok = $Tokens[$i]
        if ([string]::IsNullOrWhiteSpace($tok)) { $i++; continue }
        $norm = $tok.Trim()
        if ($norm -in @("-Help", "--help", "-help", "-h", "/?")) {
            $parsed["Help"] = $true
            $i++
            continue
        }
        $key = $norm.TrimStart('-').ToLowerInvariant()
        switch ($key) {
            "modelroots" {
                if ($i + 1 -ge $Tokens.Count) { throw "Missing value for -ModelRoots" }
                $i++
                if (-not $parsed.ContainsKey("ModelRoots")) {
                    $parsed["ModelRoots"] = [System.Collections.Generic.List[string]]::new()
                }
                $parsed["ModelRoots"].Add($Tokens[$i])
            }
            "outputdir" {
                if ($i + 1 -ge $Tokens.Count) { throw "Missing value for -OutputDir" }
                $i++
                $parsed["OutputDir"] = $Tokens[$i]
            }
            "tempdir" {
                if ($i + 1 -ge $Tokens.Count) { throw "Missing value for -TempDir" }
                $i++
                $parsed["TempDir"] = $Tokens[$i]
            }
            "datadir" {
                if ($i + 1 -ge $Tokens.Count) { throw "Missing value for -DataDir" }
                $i++
                $parsed["DataDir"] = $Tokens[$i]
            }
            "comfyurl" {
                if ($i + 1 -ge $Tokens.Count) { throw "Missing value for -ComfyUrl" }
                $i++
                $parsed["ComfyUrl"] = $Tokens[$i]
            }
            "port" {
                if ($i + 1 -ge $Tokens.Count) { throw "Missing value for -Port" }
                $i++
                $parsed["Port"] = [int]$Tokens[$i]
            }
            "frontendport" {
                if ($i + 1 -ge $Tokens.Count) { throw "Missing value for -FrontendPort" }
                $i++
                $parsed["FrontendPort"] = [int]$Tokens[$i]
            }
            "backendport" {
                if ($i + 1 -ge $Tokens.Count) { throw "Missing value for -BackendPort" }
                $i++
                $parsed["BackendPort"] = [int]$Tokens[$i]
            }
            "nobrowser" {
                $parsed["NoBrowser"] = $true
            }
            "usepip" {
                $parsed["UsePip"] = $true
            }
            "python" {
                if ($i + 1 -ge $Tokens.Count) { throw "Missing value for -Python" }
                $i++
                $parsed["Python"] = $Tokens[$i]
            }
            "novenv" {
                $parsed["NoVenv"] = $true
            }
            "cpuonly" {
                $parsed["CpuOnly"] = $true
            }
            "torchindexurl" {
                if ($i + 1 -ge $Tokens.Count) { throw "Missing value for -TorchIndexUrl" }
                $i++
                $parsed["TorchIndexUrl"] = $Tokens[$i]
            }
            default {
                throw "Unknown argument: $tok (run with -Help for supported options)"
            }
        }
        $i++
    }
    return $parsed
}

function Read-DotEnv([string]$Path) {
    $values = @{}
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $values
    }
    foreach ($rawLine in Get-Content -LiteralPath $Path -Encoding UTF8) {
        $line = $rawLine.Trim()
        if ([string]::IsNullOrWhiteSpace($line) -or $line.StartsWith("#")) { continue }
        $eqIdx = $line.IndexOf("=")
        if ($eqIdx -lt 1) { continue }
        $name = $line.Substring(0, $eqIdx).Trim()
        $val = $line.Substring($eqIdx + 1).Trim()
        if ($val.Length -ge 2) {
            if (($val.StartsWith('"') -and $val.EndsWith('"')) -or ($val.StartsWith("'") -and $val.EndsWith("'"))) {
                $val = $val.Substring(1, $val.Length - 2)
            }
        }
        $values[$name] = $val
    }
    return $values
}

function ConvertTo-EnvBool([string]$Raw) {
    if ([string]::IsNullOrWhiteSpace($Raw)) { return $false }
    return ($Raw.Trim().ToLowerInvariant() -in @("1", "true", "yes", "on"))
}

function Parse-ModelRootsSpec([string[]]$Entries) {
    $items = [System.Collections.Generic.List[string]]::new()
    foreach ($entry in $Entries) {
        if ([string]::IsNullOrWhiteSpace($entry)) { continue }
        $raw = $entry.Trim()
        if ($raw.StartsWith("[")) {
            try {
                $decoded = $raw | ConvertFrom-Json
                if ($decoded -is [System.Collections.IEnumerable] -and -not ($decoded -is [string])) {
                    foreach ($sub in $decoded) {
                        $s = [string]$sub
                        if (-not [string]::IsNullOrWhiteSpace($s)) { $items.Add($s.Trim().Trim('"')) }
                    }
                    continue
                }
            } catch {
                # Fall through to semicolon parsing below.
            }
        }
        foreach ($part in ($raw -split ';')) {
            $trimmed = $part.Trim().Trim('"')
            if (-not [string]::IsNullOrWhiteSpace($trimmed)) {
                $items.Add($trimmed)
            }
        }
    }
    return ,$items.ToArray()
}

function Resolve-ProjectDir([string]$RawPath) {
    if ([System.IO.Path]::IsPathRooted($RawPath)) {
        $full = [System.IO.Path]::GetFullPath($RawPath)
    } else {
        $full = [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $RawPath))
    }
    if (-not (Test-Path -LiteralPath $full)) {
        New-Item -ItemType Directory -Path $full -Force | Out-Null
    }
    return $full.Replace('\', '/')
}

function Wait-ForTcpPort([string]$TargetHost, [int]$TargetPort, [int]$TimeoutSeconds = 30) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        $client = New-Object System.Net.Sockets.TcpClient
        try {
            $async = $client.BeginConnect($TargetHost, $TargetPort, $null, $null)
            if ($async.AsyncWaitHandle.WaitOne(250, $false) -and $client.Connected) {
                $client.EndConnect($async)
                return $true
            }
        } catch {
            # Service not listening yet.
        } finally {
            $client.Close()
        }
        Start-Sleep -Milliseconds 300
    }
    return $false
}

function Test-BackendHealth([string]$TargetHost, [int]$TargetPort) {
    if (-not (Wait-ForTcpPort -TargetHost $TargetHost -TargetPort $TargetPort -TimeoutSeconds 1)) {
        return $false
    }
    try {
        $response = Invoke-WebRequest -Uri "http://${TargetHost}:${TargetPort}/api/health" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        return ($response.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Assert-Tool([string]$CommandName, [string]$InstallHint) {
    if (-not (Get-Command $CommandName -ErrorAction SilentlyContinue)) {
        throw "Required tool '$CommandName' was not found on PATH. $InstallHint"
    }
}

function Test-IsWindowsAppsStub([string]$ExePath) {
    if ([string]::IsNullOrWhiteSpace($ExePath)) { return $false }
    return ($ExePath -match '(?i)\\Microsoft\\WindowsApps\\python(\d+(\.\d+)?)?\.exe$')
}

function Test-PythonCandidate([string]$ExePath, [string[]]$PrefixArgs = @()) {
    if ([string]::IsNullOrWhiteSpace($ExePath)) { return $null }
    if (Test-IsWindowsAppsStub $ExePath) { return $null }

    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $probe = "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}|{sys.executable}|{sys.base_prefix}')"
        $rawOut = & $ExePath @PrefixArgs -c $probe 2>$null
        if ($LASTEXITCODE -ne 0) {
            return $null
        }
        $line = ($rawOut | Select-Object -First 1)
        if ($null -eq $line) { return $null }
        $text = ([string]$line).Trim()
        $parts = $text -split '\|', 3
        if ($parts.Count -ne 3) { return $null }
        $verParts = $parts[0] -split '\.'
        if ($verParts.Count -lt 2) { return $null }
        $major = [int]$verParts[0]
        $minor = [int]$verParts[1]
        $resolvedExe = $parts[1].Trim()
        $basePrefix = $parts[2].Trim()
        if (Test-IsWindowsAppsStub $resolvedExe) { return $null }
        return @{
            Executable = $resolvedExe
            BasePrefix = $basePrefix
            Version    = $parts[0]
            Major      = $major
            Minor      = $minor
            Valid      = ($major -gt 3 -or ($major -eq 3 -and $minor -ge 12))
        }
    } catch {
        return $null
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Resolve-SystemPython([string]$ExplicitPython, [bool]$AllowActiveEnv, [string]$ManagedVenvDir) {
    $tooOldFound = [System.Collections.Generic.List[string]]::new()

    if (-not [string]::IsNullOrWhiteSpace($ExplicitPython)) {
        $candidatePath = $ExplicitPython.Trim()
        if (Test-Path -LiteralPath $candidatePath -PathType Container) {
            $candidatePath = Join-Path $candidatePath "python.exe"
        } elseif (-not (Test-Path -LiteralPath $candidatePath -PathType Leaf)) {
            $cmd = Get-Command $candidatePath -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($null -ne $cmd -and -not [string]::IsNullOrWhiteSpace($cmd.Source)) {
                $candidatePath = $cmd.Source
            }
        }
        if (Test-IsWindowsAppsStub $candidatePath) {
            throw "Specified -Python path points to the Windows Store stub ($candidatePath). Install Python 3.12+ from https://www.python.org/downloads/ or install uv."
        }
        $info = Test-PythonCandidate -ExePath $candidatePath
        if ($null -eq $info) {
            throw "Specified Python executable could not be run: $ExplicitPython"
        }
        if (-not $info.Valid) {
            throw "MergeStudio requires Python 3.12+, but '$($info.Executable)' is Python $($info.Version)."
        }
        return $info
    }

    $managedNorm = ""
    if (-not [string]::IsNullOrWhiteSpace($ManagedVenvDir)) {
        $managedNorm = [System.IO.Path]::GetFullPath($ManagedVenvDir).TrimEnd('\').ToLowerInvariant()
    }

    $candidates = [System.Collections.Generic.List[hashtable]]::new()

    if ($AllowActiveEnv) {
        if (-not [string]::IsNullOrWhiteSpace($env:VIRTUAL_ENV)) {
            $vePy = Join-Path $env:VIRTUAL_ENV "Scripts\python.exe"
            if (Test-Path -LiteralPath $vePy -PathType Leaf) {
                $candidates.Add(@{ Exe = $vePy; Args = @() })
            }
        }
        if (-not [string]::IsNullOrWhiteSpace($env:CONDA_PREFIX)) {
            $condaPy = Join-Path $env:CONDA_PREFIX "python.exe"
            if (Test-Path -LiteralPath $condaPy -PathType Leaf) {
                $candidates.Add(@{ Exe = $condaPy; Args = @() })
            }
        }
    }

    $pyLauncher = Get-Command "py" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $pyLauncher -and -not [string]::IsNullOrWhiteSpace($pyLauncher.Source)) {
        foreach ($verFlag in @("-3.13", "-3.12", "-3")) {
            $candidates.Add(@{ Exe = $pyLauncher.Source; Args = @($verFlag) })
        }
    }

    foreach ($cmdName in @("python", "python3")) {
        $foundCmds = @(Get-Command $cmdName -All -ErrorAction SilentlyContinue)
        foreach ($cmd in $foundCmds) {
            if ($null -eq $cmd -or [string]::IsNullOrWhiteSpace($cmd.Source)) { continue }
            if (Test-IsWindowsAppsStub $cmd.Source) { continue }
            $candidates.Add(@{ Exe = $cmd.Source; Args = @() })
        }
    }

    $seenExes = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($cand in $candidates) {
        $info = Test-PythonCandidate -ExePath $cand.Exe -PrefixArgs $cand.Args
        if ($null -eq $info) { continue }
        $exeFull = [System.IO.Path]::GetFullPath($info.Executable)
        if (-not $AllowActiveEnv -and -not [string]::IsNullOrWhiteSpace($managedNorm)) {
            if ($exeFull.ToLowerInvariant().StartsWith($managedNorm + "\")) {
                continue
            }
        }
        if (-not $seenExes.Add($exeFull)) { continue }
        if ($info.Valid) {
            return $info
        }
        $tooOldFound.Add("Python $($info.Version) ($exeFull)")
    }

    if ($tooOldFound.Count -gt 0) {
        $foundList = $tooOldFound -join "; "
        throw "MergeStudio requires Python 3.12+, but only older Python installations were found: $foundList. Install Python 3.12+ from https://www.python.org/downloads/ (or install uv from https://docs.astral.sh/uv/getting-started/installation/)."
    }

    throw "No working Python 3.12+ installation was found on PATH (Windows Store stubs are ignored). Install Python 3.12+ from https://www.python.org/downloads/ (check 'Add python.exe to PATH') or install uv from https://docs.astral.sh/uv/getting-started/installation/."
}

function Test-BackendImports([string]$PythonExe) {
    if ([string]::IsNullOrWhiteSpace($PythonExe) -or -not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
        return $false
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $checkCode = "import fastapi, uvicorn, pydantic, pydantic_settings, yaml, safetensors, torch, numpy, scipy, sd_mecha, tqdm, httpx, websockets, psutil"
        & $PythonExe -c $checkCode 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Test-NvidiaGpu {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
        if ($null -ne $nvidiaSmi) {
            $gpuOut = & nvidia-smi -L 2>$null
            if ($LASTEXITCODE -eq 0 -and (($gpuOut | Out-String) -match 'GPU\s+\d+:')) {
                return $true
            }
        }
        try {
            $adapters = Get-CimInstance -ClassName Win32_VideoController -ErrorAction Stop
            foreach ($gpu in $adapters) {
                if ($gpu.Name -match '(?i)NVIDIA') { return $true }
            }
        } catch {
            # Ignore WMI/CIM failures in restricted environments.
        }
        return $false
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Ensure-PipAvailable([string]$PythonExe) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $PythonExe -m pip --version 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { return }
    } finally {
        $ErrorActionPreference = $prevEap
    }

    Write-Host "[setup] Bootstrapping pip inside Python environment (ensurepip)..." -ForegroundColor Cyan
    & $PythonExe -m ensurepip --upgrade
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to bootstrap pip in '$PythonExe' (ensurepip exit code $LASTEXITCODE)."
    }
}

function Install-BackendWithPip([string]$PythonExe, [bool]$IsCpuOnly, [string]$CustomTorchIndex) {
    $reqFile = Join-Path $BackendDir "requirements.txt"
    if (-not (Test-Path -LiteralPath $reqFile -PathType Leaf)) {
        throw "Backend requirements file not found: $reqFile"
    }

    Ensure-PipAvailable $PythonExe

    $pipArgs = [System.Collections.Generic.List[string]]::new()
    if (-not [string]::IsNullOrWhiteSpace($CustomTorchIndex)) {
        Write-Host "[setup] Using custom PyTorch wheel index: $CustomTorchIndex" -ForegroundColor Cyan
        $pipArgs.Add("--extra-index-url")
        $pipArgs.Add($CustomTorchIndex.Trim())
    } elseif ($IsCpuOnly) {
        Write-Host "[setup] CPU-only mode enabled: installing standard CPU PyTorch wheels." -ForegroundColor Cyan
    } elseif (Test-NvidiaGpu) {
        Write-Host "[setup] NVIDIA GPU detected: using PyTorch CUDA 12.8 wheel index ($DefaultCudaTorchIndex)." -ForegroundColor Cyan
        $pipArgs.Add("--extra-index-url")
        $pipArgs.Add($DefaultCudaTorchIndex)
    } else {
        Write-Host "[setup] No NVIDIA GPU detected: installing standard CPU PyTorch wheels." -ForegroundColor Cyan
    }

    Write-Host "[setup] Installing backend Python dependencies via pip (-r requirements.txt)..." -ForegroundColor Cyan
    Push-Location -LiteralPath $BackendDir
    try {
        $extraArgs = $pipArgs.ToArray()
        & $PythonExe -m pip install @extraArgs -r $reqFile
        if ($LASTEXITCODE -ne 0) {
            throw "Backend dependency setup (pip install) failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }
    Write-Host "[setup] Backend dependencies installed.`n" -ForegroundColor Green
}

# Handle direct PowerShell extra args (e.g., --help, -?)
$extraParsed = Parse-TokenList $ExtraArgs

# Merge launcher args passed from run.bat: COMMANDLINE_ARGS first, CLI args override.
$cfgTokens = Split-RawArgString $env:MERGESTUDIO_LAUNCHER_CFG_ARGS
$cliTokens = Split-RawArgString $env:MERGESTUDIO_LAUNCHER_CLI_ARGS
Remove-Item Env:MERGESTUDIO_LAUNCHER_CFG_ARGS -ErrorAction SilentlyContinue
Remove-Item Env:MERGESTUDIO_LAUNCHER_CLI_ARGS -ErrorAction SilentlyContinue

$cfgParsed = Parse-TokenList $cfgTokens
$cliParsed = Parse-TokenList $cliTokens

$mergedArgs = @{}
foreach ($source in @($cfgParsed, $cliParsed, $extraParsed)) {
    foreach ($k in $source.Keys) {
        $mergedArgs[$k] = $source[$k]
    }
}

if ($Help -or $mergedArgs.ContainsKey("Help")) {
    Show-Usage
    exit 0
}

# Apply merged run.bat args unless explicitly bound on direct PowerShell invocation.
if (-not $PSBoundParameters.ContainsKey("ModelRoots") -and $mergedArgs.ContainsKey("ModelRoots")) {
    $ModelRoots = @($mergedArgs["ModelRoots"])
}
if (-not $PSBoundParameters.ContainsKey("OutputDir") -and $mergedArgs.ContainsKey("OutputDir")) {
    $OutputDir = [string]$mergedArgs["OutputDir"]
}
if (-not $PSBoundParameters.ContainsKey("TempDir") -and $mergedArgs.ContainsKey("TempDir")) {
    $TempDir = [string]$mergedArgs["TempDir"]
}
if (-not $PSBoundParameters.ContainsKey("DataDir") -and $mergedArgs.ContainsKey("DataDir")) {
    $DataDir = [string]$mergedArgs["DataDir"]
}
if (-not $PSBoundParameters.ContainsKey("ComfyUrl") -and $mergedArgs.ContainsKey("ComfyUrl")) {
    $ComfyUrl = [string]$mergedArgs["ComfyUrl"]
}
if (-not $PSBoundParameters.ContainsKey("Port") -and $mergedArgs.ContainsKey("Port")) {
    $Port = [int]$mergedArgs["Port"]
}
if (-not $PSBoundParameters.ContainsKey("FrontendPort") -and $mergedArgs.ContainsKey("FrontendPort")) {
    $FrontendPort = [int]$mergedArgs["FrontendPort"]
}
if (-not $PSBoundParameters.ContainsKey("BackendPort") -and $mergedArgs.ContainsKey("BackendPort")) {
    $BackendPort = [int]$mergedArgs["BackendPort"]
}
if (-not $PSBoundParameters.ContainsKey("NoBrowser") -and $mergedArgs.ContainsKey("NoBrowser")) {
    $NoBrowser = [bool]$mergedArgs["NoBrowser"]
}
if (-not $PSBoundParameters.ContainsKey("UsePip") -and $mergedArgs.ContainsKey("UsePip")) {
    $UsePip = [bool]$mergedArgs["UsePip"]
}
if (-not $PSBoundParameters.ContainsKey("Python") -and $mergedArgs.ContainsKey("Python")) {
    $Python = [string]$mergedArgs["Python"]
}
if (-not $PSBoundParameters.ContainsKey("NoVenv") -and $mergedArgs.ContainsKey("NoVenv")) {
    $NoVenv = [bool]$mergedArgs["NoVenv"]
}
if (-not $PSBoundParameters.ContainsKey("CpuOnly") -and $mergedArgs.ContainsKey("CpuOnly")) {
    $CpuOnly = [bool]$mergedArgs["CpuOnly"]
}
if (-not $PSBoundParameters.ContainsKey("TorchIndexUrl") -and $mergedArgs.ContainsKey("TorchIndexUrl")) {
    $TorchIndexUrl = [string]$mergedArgs["TorchIndexUrl"]
}

if ($Port -gt 0 -and -not $PSBoundParameters.ContainsKey("FrontendPort") -and -not $mergedArgs.ContainsKey("FrontendPort")) {
    $FrontendPort = $Port
}

if ($FrontendPort -lt 1 -or $FrontendPort -gt 65535) {
    throw "Invalid frontend port: $FrontendPort (must be between 1 and 65535)"
}
if ($BackendPort -lt 1 -or $BackendPort -gt 65535) {
    throw "Invalid backend port: $BackendPort (must be between 1 and 65535)"
}

# Load repo-root .env as fallback values below CLI / COMMANDLINE_ARGS.
$dotEnv = Read-DotEnv $EnvFilePath

$effectiveModelRootsRaw = @()
if ($ModelRoots.Count -gt 0) {
    $effectiveModelRootsRaw = $ModelRoots
} elseif ($dotEnv.ContainsKey("MERGESTUDIO_MODEL_ROOTS") -and -not [string]::IsNullOrWhiteSpace($dotEnv["MERGESTUDIO_MODEL_ROOTS"])) {
    $effectiveModelRootsRaw = @($dotEnv["MERGESTUDIO_MODEL_ROOTS"])
} elseif (-not [string]::IsNullOrWhiteSpace($env:MERGESTUDIO_MODEL_ROOTS)) {
    $effectiveModelRootsRaw = @($env:MERGESTUDIO_MODEL_ROOTS)
}

if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    if ($dotEnv.ContainsKey("MERGESTUDIO_OUTPUT_DIR") -and -not [string]::IsNullOrWhiteSpace($dotEnv["MERGESTUDIO_OUTPUT_DIR"])) {
        $OutputDir = $dotEnv["MERGESTUDIO_OUTPUT_DIR"]
    } elseif (-not [string]::IsNullOrWhiteSpace($env:MERGESTUDIO_OUTPUT_DIR)) {
        $OutputDir = $env:MERGESTUDIO_OUTPUT_DIR
    } else {
        $OutputDir = ".\outputs"
    }
}

if ([string]::IsNullOrWhiteSpace($TempDir)) {
    if ($dotEnv.ContainsKey("MERGESTUDIO_TEMP_DIR") -and -not [string]::IsNullOrWhiteSpace($dotEnv["MERGESTUDIO_TEMP_DIR"])) {
        $TempDir = $dotEnv["MERGESTUDIO_TEMP_DIR"]
    } elseif (-not [string]::IsNullOrWhiteSpace($env:MERGESTUDIO_TEMP_DIR)) {
        $TempDir = $env:MERGESTUDIO_TEMP_DIR
    } else {
        $TempDir = ".\.runtime\tmp"
    }
}

if ([string]::IsNullOrWhiteSpace($DataDir)) {
    if ($dotEnv.ContainsKey("MERGESTUDIO_DATA_DIR") -and -not [string]::IsNullOrWhiteSpace($dotEnv["MERGESTUDIO_DATA_DIR"])) {
        $DataDir = $dotEnv["MERGESTUDIO_DATA_DIR"]
    } elseif (-not [string]::IsNullOrWhiteSpace($env:MERGESTUDIO_DATA_DIR)) {
        $DataDir = $env:MERGESTUDIO_DATA_DIR
    } else {
        $DataDir = ".\.runtime\data"
    }
}

if ([string]::IsNullOrWhiteSpace($ComfyUrl)) {
    if ($dotEnv.ContainsKey("MERGESTUDIO_COMFYUI_URL") -and -not [string]::IsNullOrWhiteSpace($dotEnv["MERGESTUDIO_COMFYUI_URL"])) {
        $ComfyUrl = $dotEnv["MERGESTUDIO_COMFYUI_URL"]
    } elseif (-not [string]::IsNullOrWhiteSpace($env:MERGESTUDIO_COMFYUI_URL)) {
        $ComfyUrl = $env:MERGESTUDIO_COMFYUI_URL
    }
}

$defaultDevice = ""
if ($dotEnv.ContainsKey("MERGESTUDIO_DEFAULT_DEVICE")) {
    $defaultDevice = $dotEnv["MERGESTUDIO_DEFAULT_DEVICE"]
} elseif (-not [string]::IsNullOrWhiteSpace($env:MERGESTUDIO_DEFAULT_DEVICE)) {
    $defaultDevice = $env:MERGESTUDIO_DEFAULT_DEVICE
}

$defaultThreads = ""
if ($dotEnv.ContainsKey("MERGESTUDIO_DEFAULT_THREADS")) {
    $defaultThreads = $dotEnv["MERGESTUDIO_DEFAULT_THREADS"]
} elseif (-not [string]::IsNullOrWhiteSpace($env:MERGESTUDIO_DEFAULT_THREADS)) {
    $defaultThreads = $env:MERGESTUDIO_DEFAULT_THREADS
}

# Python runtime option fallbacks from .env / environment.
if (-not $UsePip -and -not $PSBoundParameters.ContainsKey("UsePip") -and -not $mergedArgs.ContainsKey("UsePip")) {
    if ($dotEnv.ContainsKey("MERGESTUDIO_USE_PIP")) {
        $UsePip = ConvertTo-EnvBool $dotEnv["MERGESTUDIO_USE_PIP"]
    } elseif (-not [string]::IsNullOrWhiteSpace($env:MERGESTUDIO_USE_PIP)) {
        $UsePip = ConvertTo-EnvBool $env:MERGESTUDIO_USE_PIP
    }
}

if ([string]::IsNullOrWhiteSpace($Python)) {
    if ($dotEnv.ContainsKey("MERGESTUDIO_PYTHON") -and -not [string]::IsNullOrWhiteSpace($dotEnv["MERGESTUDIO_PYTHON"])) {
        $Python = $dotEnv["MERGESTUDIO_PYTHON"]
    } elseif (-not [string]::IsNullOrWhiteSpace($env:MERGESTUDIO_PYTHON)) {
        $Python = $env:MERGESTUDIO_PYTHON
    }
}

if (-not $NoVenv -and -not $PSBoundParameters.ContainsKey("NoVenv") -and -not $mergedArgs.ContainsKey("NoVenv")) {
    if ($dotEnv.ContainsKey("MERGESTUDIO_NO_VENV")) {
        $NoVenv = ConvertTo-EnvBool $dotEnv["MERGESTUDIO_NO_VENV"]
    } elseif (-not [string]::IsNullOrWhiteSpace($env:MERGESTUDIO_NO_VENV)) {
        $NoVenv = ConvertTo-EnvBool $env:MERGESTUDIO_NO_VENV
    }
}

if (-not $CpuOnly -and -not $PSBoundParameters.ContainsKey("CpuOnly") -and -not $mergedArgs.ContainsKey("CpuOnly")) {
    if ($dotEnv.ContainsKey("MERGESTUDIO_CPU_ONLY")) {
        $CpuOnly = ConvertTo-EnvBool $dotEnv["MERGESTUDIO_CPU_ONLY"]
    } elseif (-not [string]::IsNullOrWhiteSpace($env:MERGESTUDIO_CPU_ONLY)) {
        $CpuOnly = ConvertTo-EnvBool $env:MERGESTUDIO_CPU_ONLY
    }
}

if ([string]::IsNullOrWhiteSpace($TorchIndexUrl)) {
    if ($dotEnv.ContainsKey("MERGESTUDIO_TORCH_INDEX_URL") -and -not [string]::IsNullOrWhiteSpace($dotEnv["MERGESTUDIO_TORCH_INDEX_URL"])) {
        $TorchIndexUrl = $dotEnv["MERGESTUDIO_TORCH_INDEX_URL"]
    } elseif (-not [string]::IsNullOrWhiteSpace($env:MERGESTUDIO_TORCH_INDEX_URL)) {
        $TorchIndexUrl = $env:MERGESTUDIO_TORCH_INDEX_URL
    }
}

# Verify Node.js / npm prerequisites on PATH.
Assert-Tool "node" "Install Node.js LTS from https://nodejs.org/"
Assert-Tool "npm" "Install Node.js LTS (includes npm) from https://nodejs.org/"

# Resolve Python runtime: prefer uv when available unless a pip/Python override is requested.
$hasUv = [bool](Get-Command "uv" -ErrorAction SilentlyContinue)
$forcePipMode = [bool](
    $UsePip -or
    (-not [string]::IsNullOrWhiteSpace($Python)) -or
    $NoVenv -or
    $CpuOnly -or
    (-not [string]::IsNullOrWhiteSpace($TorchIndexUrl))
)

$backendVenv = Join-Path $BackendDir ".venv"
$backendVenvPython = Join-Path $backendVenv "Scripts\python.exe"
$backendPythonExe = ""
$runtimeModeLabel = ""

if ($hasUv -and -not $forcePipMode) {
    $runtimeModeLabel = "uv"
    $venvHealthy = (Test-Path -LiteralPath $backendVenvPython -PathType Leaf) -and (Test-BackendImports $backendVenvPython)
    if (-not $venvHealthy) {
        Write-Host "[setup] Syncing backend Python dependencies via uv (uv sync)..." -ForegroundColor Cyan
        Push-Location -LiteralPath $BackendDir
        try {
            & uv sync
            if ($LASTEXITCODE -ne 0) {
                throw "Backend dependency setup (uv sync) failed with exit code $LASTEXITCODE"
            }
        } finally {
            Pop-Location
        }
        if (-not (Test-Path -LiteralPath $backendVenvPython -PathType Leaf)) {
            throw "Expected backend virtual environment interpreter was not created at: $backendVenvPython"
        }
        Write-Host "[setup] Backend dependencies installed.`n" -ForegroundColor Green
    }
    $backendPythonExe = $backendVenvPython
} elseif ($NoVenv) {
    $sysPy = Resolve-SystemPython -ExplicitPython $Python -AllowActiveEnv $true -ManagedVenvDir $backendVenv
    $backendPythonExe = $sysPy.Executable
    $runtimeModeLabel = "python-direct (Python $($sysPy.Version))"
    if (-not (Test-BackendImports $backendPythonExe)) {
        Write-Host "[setup] Missing backend packages in $($sysPy.Executable); installing via pip..." -ForegroundColor Cyan
        Install-BackendWithPip -PythonExe $backendPythonExe -IsCpuOnly ([bool]$CpuOnly) -CustomTorchIndex $TorchIndexUrl
    }
} else {
    $existingVenvInfo = $null
    if (Test-Path -LiteralPath $backendVenvPython -PathType Leaf) {
        $existingVenvInfo = Test-PythonCandidate -ExePath $backendVenvPython
    }

    if ([string]::IsNullOrWhiteSpace($Python) -and $null -ne $existingVenvInfo -and $existingVenvInfo.Valid) {
        $runtimeModeLabel = "pip-venv (Python $($existingVenvInfo.Version))"
        if (-not (Test-BackendImports $backendVenvPython)) {
            Install-BackendWithPip -PythonExe $backendVenvPython -IsCpuOnly ([bool]$CpuOnly) -CustomTorchIndex $TorchIndexUrl
        }
    } else {
        $sysPy = Resolve-SystemPython -ExplicitPython $Python -AllowActiveEnv $false -ManagedVenvDir $backendVenv
        $runtimeModeLabel = "pip-venv (Python $($sysPy.Version))"
        if ($null -ne $existingVenvInfo -and -not [string]::IsNullOrWhiteSpace($Python)) {
            $sameBase = [string]::Equals(
                [System.IO.Path]::GetFullPath($existingVenvInfo.BasePrefix).TrimEnd('\'),
                [System.IO.Path]::GetFullPath($sysPy.BasePrefix).TrimEnd('\'),
                [System.StringComparison]::OrdinalIgnoreCase
            )
            if (-not $sameBase) {
                throw "Existing backend\.venv was created from Python $($existingVenvInfo.Version) ($($existingVenvInfo.BasePrefix)), but -Python requested Python $($sysPy.Version) ($($sysPy.BasePrefix)). Delete '$backendVenv' to rebuild it with the requested Python, or pass -NoVenv to run directly."
            }
        }
        if (-not (Test-Path -LiteralPath $backendVenvPython -PathType Leaf)) {
            if (-not $hasUv -and -not $UsePip) {
                Write-Host "[setup] 'uv' not found on PATH; using system Python $($sysPy.Version) ($($sysPy.Executable))." -ForegroundColor Yellow
            }
            Write-Host "[setup] Creating backend virtual environment ($backendVenv)..." -ForegroundColor Cyan
            & $sysPy.Executable -m venv $backendVenv
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $backendVenvPython -PathType Leaf)) {
                throw "Failed to create backend virtual environment with '$($sysPy.Executable)' (exit code $LASTEXITCODE)."
            }
        } elseif ($null -ne $existingVenvInfo -and -not $existingVenvInfo.Valid) {
            throw "Existing backend\.venv uses unsupported Python $($existingVenvInfo.Version). Delete '$backendVenv' and relaunch to recreate it with Python $($sysPy.Version)."
        }
        if (-not (Test-BackendImports $backendVenvPython)) {
            Install-BackendWithPip -PythonExe $backendVenvPython -IsCpuOnly ([bool]$CpuOnly) -CustomTorchIndex $TorchIndexUrl
        }
    }
    $backendPythonExe = $backendVenvPython
}

$frontendModules = Join-Path $FrontendDir "node_modules"
$frontendPkgJson = Join-Path $FrontendDir "package.json"
$frontendPkgLock = Join-Path $frontendModules ".package-lock.json"
$needsNpmInstall = (-not (Test-Path -LiteralPath $frontendModules -PathType Container)) -or
    (-not (Test-Path -LiteralPath $frontendPkgLock -PathType Leaf)) -or
    ((Get-Item -LiteralPath $frontendPkgJson).LastWriteTimeUtc -gt (Get-Item -LiteralPath $frontendPkgLock).LastWriteTimeUtc)
if ($needsNpmInstall) {
    Write-Host "[setup] Syncing frontend packages (npm install)..." -ForegroundColor Cyan
    Push-Location -LiteralPath $FrontendDir
    try {
        & npm.cmd install
        if ($LASTEXITCODE -ne 0) {
            throw "Frontend dependency setup (npm install) failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }
    Write-Host "[setup] Frontend dependencies synced.`n" -ForegroundColor Green
}

# Normalize ModelRoots to forward slashes so JSON serialization never mangles escapes.
$normalized = [System.Collections.Generic.List[string]]::new()
foreach ($entry in (Parse-ModelRootsSpec $effectiveModelRootsRaw)) {
    if (-not (Test-Path -LiteralPath $entry -PathType Container)) {
        throw "ModelRoots path does not exist or is not a directory: $entry"
    }
    $full = (Resolve-Path -LiteralPath $entry).Path.Replace('\', '/')
    $normalized.Add($full)
}

# CRITICAL: Always serialize -ModelRoots as a JSON array (even for a single root path).
# Use -AsArray on PowerShell 7+; fall back to -InputObject @($normalized) on Windows PowerShell 5.1.
if ((Get-Command ConvertTo-Json).Parameters.ContainsKey("AsArray")) {
    $modelRootsJson = ConvertTo-Json -InputObject @($normalized) -AsArray -Compress
} else {
    $modelRootsJson = ConvertTo-Json -InputObject @($normalized) -Compress
}

$resolvedOutput = Resolve-ProjectDir $OutputDir
$resolvedTemp = Resolve-ProjectDir $TempDir
$resolvedData = Resolve-ProjectDir $DataDir
$trimmedComfy = if ($null -ne $ComfyUrl) { $ComfyUrl.Trim().TrimEnd('/') } else { "" }

$env:MERGESTUDIO_MODEL_ROOTS = $modelRootsJson
$env:MERGESTUDIO_OUTPUT_DIR = $resolvedOutput
$env:MERGESTUDIO_TEMP_DIR = $resolvedTemp
$env:MERGESTUDIO_DATA_DIR = $resolvedData
if (-not [string]::IsNullOrWhiteSpace($trimmedComfy)) {
    $env:MERGESTUDIO_COMFYUI_URL = $trimmedComfy
} else {
    Remove-Item Env:MERGESTUDIO_COMFYUI_URL -ErrorAction SilentlyContinue
}
if (-not [string]::IsNullOrWhiteSpace($defaultDevice)) {
    $env:MERGESTUDIO_DEFAULT_DEVICE = $defaultDevice
}
if (-not [string]::IsNullOrWhiteSpace($defaultThreads)) {
    $env:MERGESTUDIO_DEFAULT_THREADS = $defaultThreads
}

$frontendUrl = "http://localhost:$FrontendPort"

Write-Host "MergeStudio Launcher" -ForegroundColor Cyan
Write-Host "  Runtime     : $runtimeModeLabel -> $backendPythonExe" -ForegroundColor DarkGray
Write-Host "  Model Roots : $env:MERGESTUDIO_MODEL_ROOTS" -ForegroundColor DarkGray
Write-Host "  Output Dir  : $env:MERGESTUDIO_OUTPUT_DIR" -ForegroundColor DarkGray
Write-Host "  Temp Dir    : $env:MERGESTUDIO_TEMP_DIR" -ForegroundColor DarkGray
Write-Host "  Data Dir    : $env:MERGESTUDIO_DATA_DIR" -ForegroundColor DarkGray
if ($env:MERGESTUDIO_COMFYUI_URL) {
    Write-Host "  ComfyUI URL : $env:MERGESTUDIO_COMFYUI_URL" -ForegroundColor DarkGray
} else {
    Write-Host "  ComfyUI URL : (disabled)" -ForegroundColor DarkGray
}
Write-Host "  Backend     : http://127.0.0.1:$BackendPort" -ForegroundColor Green
Write-Host "  Frontend    : $frontendUrl" -ForegroundColor Green
if ($normalized.Count -eq 0) {
    Write-Host "  Note        : No model folders configured yet. Pass -ModelRoots or edit .env." -ForegroundColor Yellow
}
Write-Host "Press Ctrl+C to stop both services.`n" -ForegroundColor DarkGray

$backendScript = {
    param($WorkDir, $PythonExe, $Port, $RootsJson, $OutDir, $TmpDir, $DatDir, $Comfy, $Device, $Threads)
    $ErrorActionPreference = "Continue"
    $env:MERGESTUDIO_MODEL_ROOTS = $RootsJson
    $env:MERGESTUDIO_OUTPUT_DIR = $OutDir
    $env:MERGESTUDIO_TEMP_DIR = $TmpDir
    $env:MERGESTUDIO_DATA_DIR = $DatDir
    if (-not [string]::IsNullOrWhiteSpace($Comfy)) {
        $env:MERGESTUDIO_COMFYUI_URL = $Comfy
    }
    if (-not [string]::IsNullOrWhiteSpace($Device)) {
        $env:MERGESTUDIO_DEFAULT_DEVICE = $Device
    }
    if (-not [string]::IsNullOrWhiteSpace($Threads)) {
        $env:MERGESTUDIO_DEFAULT_THREADS = $Threads
    }
    Set-Location -LiteralPath $WorkDir
    & $PythonExe -m uvicorn app.main:app --host 127.0.0.1 --port $Port 2>&1 | ForEach-Object { "[backend] $_" }
}

$frontendScript = {
    param($WorkDir, $Port)
    $ErrorActionPreference = "Continue"
    Set-Location -LiteralPath $WorkDir
    & npm.cmd run dev -- --port $Port 2>&1 | ForEach-Object { "[frontend] $_" }
}

$backendJob = Start-Job -Name "mergestudio-backend" -ScriptBlock $backendScript -ArgumentList @(
    $BackendDir, $backendPythonExe, $BackendPort, $modelRootsJson, $resolvedOutput, $resolvedTemp, $resolvedData, $trimmedComfy, $defaultDevice, $defaultThreads
)
$frontendJob = Start-Job -Name "mergestudio-frontend" -ScriptBlock $frontendScript -ArgumentList @(
    $FrontendDir, $FrontendPort
)

function Flush-JobOutput($Job) {
    if ($null -eq $Job) { return }
    $items = Receive-Job -Job $Job -Keep:$false 2>&1
    foreach ($item in $items) {
        if ($item -is [System.Management.Automation.ErrorRecord]) {
            Write-Host $item.ToString() -ForegroundColor Red
            if ($item.Exception -and $item.Exception.Message) {
                Write-Host $item.Exception.Message -ForegroundColor DarkRed
            }
        } else {
            Write-Host $item
        }
    }
}

$browserOpened = $NoBrowser.IsPresent
$frontendReady = $false
$backendReady = $false
$startTime = Get-Date
$exitCode = 0

try {
    while ($true) {
        Flush-JobOutput $backendJob
        Flush-JobOutput $frontendJob

        if (-not $browserOpened) {
            if (-not $frontendReady) {
                $frontendReady = Wait-ForTcpPort -TargetHost "127.0.0.1" -TargetPort $FrontendPort -TimeoutSeconds 1
            }
            if (-not $backendReady) {
                $backendReady = Test-BackendHealth -TargetHost "127.0.0.1" -TargetPort $BackendPort
            }

            if ($frontendReady -and $backendReady) {
                Write-Host "[launcher] Backend and frontend are ready. Opening $frontendUrl in your default browser..." -ForegroundColor Green
                Start-Process $frontendUrl
                $browserOpened = $true
            } elseif (((Get-Date) - $startTime).TotalSeconds -ge 45) {
                $waitingOn = @()
                if (-not $backendReady) { $waitingOn += "backend (http://127.0.0.1:$BackendPort/api/health)" }
                if (-not $frontendReady) { $waitingOn += "frontend (port $FrontendPort)" }
                Write-Host "[launcher] Timed out after 45s waiting for $($waitingOn -join ' and '). Open $frontendUrl manually once ready." -ForegroundColor Yellow
                $browserOpened = $true
            }
        }

        if ($backendJob.State -in @("Failed", "Stopped", "Completed")) {
            Write-Host "[backend] Exited with state: $($backendJob.State)" -ForegroundColor Yellow
            if ($backendJob.ChildJobs.Count -gt 0 -and $backendJob.ChildJobs[0].JobStateInfo.Reason) {
                Write-Host "[backend] Reason: $($backendJob.ChildJobs[0].JobStateInfo.Reason)" -ForegroundColor Red
            }
            $exitCode = 1
            break
        }
        if ($frontendJob.State -in @("Failed", "Stopped", "Completed")) {
            Write-Host "[frontend] Exited with state: $($frontendJob.State)" -ForegroundColor Yellow
            if ($frontendJob.ChildJobs.Count -gt 0 -and $frontendJob.ChildJobs[0].JobStateInfo.Reason) {
                Write-Host "[frontend] Reason: $($frontendJob.ChildJobs[0].JobStateInfo.Reason)" -ForegroundColor Red
            }
            $exitCode = 1
            break
        }
        Start-Sleep -Milliseconds 250
    }
} finally {
    Write-Host "`nStopping MergeStudio services..." -ForegroundColor Cyan
    foreach ($job in @($backendJob, $frontendJob)) {
        if ($null -ne $job) {
            Flush-JobOutput $job
            Stop-Job -Job $job -ErrorAction SilentlyContinue
            Remove-Job -Job $job -Force -ErrorAction SilentlyContinue
        }
    }
}

if ($exitCode -ne 0) {
    exit $exitCode
}
