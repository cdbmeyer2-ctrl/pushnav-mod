[CmdletBinding()]
param(
    [string]$Root = "C:\Users\18123\Downloads\pushnav-4f563af0\pushnav-4f563af0eccf452fbdb629eef4442edcba1440c1",
    [string]$PatchRef = "sensorlog-udp-integration",
    [int]$SensorLogPort = 8766,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$Repo = "cdbmeyer2-ctrl/pushnav-mod"
$RawBase = "https://raw.githubusercontent.com/$Repo"
$PatchFiles = @(
    "python/evf/imu/iphone_motion.py",
    "python/evf/imu/sensorlog_udp.py",
    "python/evf/engine/engine.py",
    "python/evf/config/manager.py",
    "tests/test_iphone_motion.py",
    "tests/test_engine_location.py",
    "tests/test_sensorlog_udp.py"
)
$BaselineFiles = @(
    "python/evf/imu/iphone_motion.py",
    "python/evf/engine/engine.py",
    "python/evf/config/manager.py",
    "tests/test_iphone_motion.py",
    "tests/test_engine_location.py"
)

function Normalize-Text([string]$Value) {
    if ($null -eq $Value) { return "" }
    $lf = [string][char]10
    $cr = [string][char]13
    return $Value.TrimStart([char]0xFEFF).Replace($cr + $lf, $lf).Replace($cr, $lf)
}

function Get-RemoteText([string]$Url) {
    $response = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 30
    if ($response.StatusCode -ne 200) {
        throw "HTTP $($response.StatusCode) while downloading $Url"
    }
    return [string]$response.Content
}

if (-not (Test-Path -LiteralPath $Root -PathType Container)) {
    throw "PushNav root directory not found: $Root"
}
$Root = (Resolve-Path -LiteralPath $Root).Path
$PythonRoot = Join-Path $Root "python"
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$ConfigPath = Join-Path $env:APPDATA "ElectronicViewfinder\config.json"
$backupRoot = $null

Write-Host "PushNav SensorLog UDP integration" -ForegroundColor Cyan
Write-Host "Root: $Root"
Write-Host "Patch branch: $PatchRef"
Write-Host "UDP port: $SensorLogPort"

$PythonExe = $null
$PythonPrefixArgs = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    try {
        & py -3.13 -c "import sys; assert (3,12) <= sys.version_info[:2] < (3,14)" 2>$null
        if ($LASTEXITCODE -eq 0) {
            $PythonExe = (Get-Command py).Source
            $PythonPrefixArgs = @("-3.13")
        }
    } catch { }
}
if (-not $PythonExe -and (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
    $PythonExe = $VenvPython
}
if (-not $PythonExe) {
    $command = Get-Command python -ErrorAction SilentlyContinue
    if ($command) { $PythonExe = $command.Source }
}
if (-not $PythonExe) {
    throw "Python was not found. Install Python 3.12 or 3.13, or restore the PushNav .venv."
}
$pythonVersion = & $PythonExe @PythonPrefixArgs --version 2>&1
Write-Host "Python: $pythonVersion"
if ($pythonVersion -match "3\.14") {
    Write-Warning "The project declares Python >=3.12,<3.14. Local tests will still be attempted; CI validation uses Python 3.13."
}

$stage = Join-Path $env:TEMP ("PushNav-SensorLog-Stage-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $stage -Force | Out-Null
try {
    foreach ($relative in $PatchFiles) {
        $url = "$RawBase/$PatchRef/PushNav-SensorLog-Source/$relative"
        $remote = Get-RemoteText $url
        $destination = Join-Path $stage $relative
        $parent = Split-Path -Parent $destination
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
        [System.IO.File]::WriteAllText(
            $destination,
            (Normalize-Text $remote),
            [System.Text.UTF8Encoding]::new($false)
        )
    }

    Write-Host ""
    Write-Host "Preflight: verifying local files against the uploaded baseline..." -ForegroundColor Cyan
    $mismatches = @()
    foreach ($relative in $PatchFiles) {
        $localPath = Join-Path $Root $relative
        $stagedPath = Join-Path $stage $relative
        $patchText = Normalize-Text ([System.IO.File]::ReadAllText($stagedPath))
        $isBaselineFile = $BaselineFiles -contains $relative

        if (-not (Test-Path -LiteralPath $localPath -PathType Leaf)) {
            if ($isBaselineFile) {
                $mismatches += "$relative (missing locally)"
            }
            continue
        }

        $local = Normalize-Text ([System.IO.File]::ReadAllText($localPath))
        if ($local -ceq $patchText) {
            # Already patched: safe to re-run and refresh the backup.
            continue
        }

        if ($isBaselineFile) {
            $baselineUrl = "$RawBase/main/PushNav-SensorLog-Source/$relative"
            $baseline = Normalize-Text (Get-RemoteText $baselineUrl)
            if ($local -cne $baseline) {
                $mismatches += "$relative (matches neither baseline nor patch)"
            }
        } else {
            # A new file may be absent or already identical, but never replace
            # an unrelated file that happens to have the same destination.
            $mismatches += "$relative (new file already exists with different content)"
        }
    }
    if ($mismatches.Count -gt 0) {
        throw ("Preflight stopped without changing files. Resolve these local source conflicts: " +
            ($mismatches -join "; ") +
            ". No source or config files were modified.")
    }
    Write-Host "Preflight passed: each existing file matches either the uploaded baseline or this patch." -ForegroundColor Green

    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $backupRoot = Join-Path (Split-Path -Parent $Root) "PushNav-SensorLog-Backups\$stamp"
    New-Item -ItemType Directory -Path $backupRoot -Force | Out-Null

    foreach ($relative in $PatchFiles) {
        $destination = Join-Path $Root $relative
        $backup = Join-Path $backupRoot $relative
        $destinationParent = Split-Path -Parent $destination
        $backupParent = Split-Path -Parent $backup
        New-Item -ItemType Directory -Path $destinationParent -Force | Out-Null
        New-Item -ItemType Directory -Path $backupParent -Force | Out-Null
        if (Test-Path -LiteralPath $destination -PathType Leaf) {
            Copy-Item -LiteralPath $destination -Destination $backup -Force
        }
        Copy-Item -LiteralPath (Join-Path $stage $relative) -Destination $destination -Force
    }

    if (-not (Test-Path -LiteralPath $ConfigPath -PathType Leaf)) {
        throw "PushNav config not found: $ConfigPath. Source patch is installed; config was not changed."
    }
    Copy-Item -LiteralPath $ConfigPath -Destination (Join-Path $backupRoot "config.json") -Force
    $config = Get-Content -LiteralPath $ConfigPath -Raw | ConvertFrom-Json
    if ($null -eq $config.imu) {
        $config | Add-Member -MemberType NoteProperty -Name imu -Value ([pscustomobject]@{}) -Force
    }
    if ($config.imu.PSObject.Properties["source"]) {
        $config.imu.source = "sensorlog"
    } else {
        $config.imu | Add-Member -MemberType NoteProperty -Name source -Value "sensorlog"
    }
    if ($config.imu.PSObject.Properties["sensorlog_udp_port"]) {
        $config.imu.sensorlog_udp_port = $SensorLogPort
    } else {
        $config.imu | Add-Member -MemberType NoteProperty -Name sensorlog_udp_port -Value $SensorLogPort
    }
    $configJson = ConvertTo-Json -InputObject $config -Depth 64
    [System.IO.File]::WriteAllText(
        $ConfigPath,
        ($configJson + [Environment]::NewLine),
        [System.Text.UTF8Encoding]::new($false)
    )

    Write-Host ""
    Write-Host "Installed SensorLog UDP integration files." -ForegroundColor Green
    Write-Host "Backup: $backupRoot"
    Write-Host "Config: $ConfigPath (imu.source=sensorlog, UDP port=$SensorLogPort)"

    $env:PYTHONPATH = $PythonRoot
    Write-Host ""
    Write-Host "Compiling PushNav Python modules..." -ForegroundColor Cyan
    & $PythonExe @PythonPrefixArgs -m compileall -q (Join-Path $Root "python\evf")
    if ($LASTEXITCODE -ne 0) {
        throw "Python compileall failed with exit code $LASTEXITCODE. Backup: $backupRoot"
    }
    Write-Host "Compileall passed." -ForegroundColor Green

    if (-not $SkipTests) {
        Write-Host ""
        Write-Host "Running the complete PushNav test suite..." -ForegroundColor Cyan
        Push-Location $Root
        try {
            & $PythonExe @PythonPrefixArgs -m pytest -q tests
            $testExit = $LASTEXITCODE
        } finally {
            Pop-Location
        }
        if ($testExit -ne 0) {
            throw "Pytest failed with exit code $testExit. Backup: $backupRoot"
        }
        Write-Host "All tests passed." -ForegroundColor Green
    }

    Write-Host ""
    Write-Host "SensorLog UDP patch complete." -ForegroundColor Green
    Write-Host "SensorLog settings: Client / UDP / laptop IP / port $SensorLogPort."
    Write-Host "Keep 'fill missing data from previous data' OFF."
    Write-Host "SkySafari remains unchanged; PushNav remains the pointing source."
} catch {
    Write-Error $_
    if ($backupRoot) {
        Write-Host "Backups are retained in: $backupRoot" -ForegroundColor Yellow
    }
    throw
} finally {
    if (Test-Path -LiteralPath $stage) {
        Remove-Item -LiteralPath $stage -Recurse -Force
    }
}
