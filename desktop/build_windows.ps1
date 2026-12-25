param(
    [switch]$SkipInstaller,
    [switch]$UseSystemPython
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

$DesktopRequirements = Join-Path $ProjectRoot "requirements-desktop.txt"
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

Write-Host "[1/6] Checking Python environment..." -ForegroundColor Cyan

if (-not $UseSystemPython -and (Test-Path $VenvPython)) {
    $BuildPython = $VenvPython
}
elseif ($UseSystemPython) {
    $PyCmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if (-not $PyCmd) {
        throw "System python.exe was not found in PATH."
    }
    $BuildPython = $PyCmd.Source
}
else {
    throw "The project .venv was not found at .venv\Scripts\python.exe. Create it first (python -m venv .venv) or re-run with -UseSystemPython."
}

$PythonInfo = & $BuildPython -c "import sys, struct; print('|'.join([sys.implementation.name, '.'.join(map(str, sys.version_info[:3])), str(struct.calcsize('P') * 8), sys.platform]))"
if ($LASTEXITCODE -ne 0) {
    throw "Could not inspect the Python interpreter at $BuildPython."
}

$PythonParts = $PythonInfo.Trim().Split("|")
if ($PythonParts.Count -ne 4) {
    throw "Unexpected Python environment information: $PythonInfo"
}

$Implementation = $PythonParts[0]
$PythonVersion = $PythonParts[1]
$PythonBits = $PythonParts[2]
$PythonPlatform = $PythonParts[3]
$VerObj = [version]$PythonVersion

if ($Implementation -ne "cpython") {
    throw "CPython is required. Found: $Implementation"
}
if ($VerObj.Major -lt 3 -or ($VerObj.Major -eq 3 -and $VerObj.Minor -lt 10)) {
    throw "Python 3.10 or newer is required. Found: $PythonVersion"
}
if ($PythonBits -ne "64") {
    throw "64-bit Python is required. Found: $PythonBits-bit."
}
if ($PythonPlatform -ne "win32") {
    throw "This build script must run on Windows. Found platform: $PythonPlatform"
}

Write-Host "Using CPython $PythonVersion x64 ($BuildPython)." -ForegroundColor Green

if (-not (Test-Path $DesktopRequirements)) {
    throw "requirements-desktop.txt was not found."
}

Write-Host "[2/6] Installing desktop packaging dependencies into .venv..." -ForegroundColor Cyan

& $BuildPython -m pip install -r $DesktopRequirements
if ($LASTEXITCODE -ne 0) {
    throw "Desktop dependency installation failed."
}

Write-Host "[3/6] Checking required project files and Python sources..." -ForegroundColor Cyan

$RequiredPaths = @(
    "desktop_launcher.py",
    "web_server.py",
    "game_engine.py",
    "ai_simulation.py",
    "map_passability.py",
    "neuroplayer_runtime.py",
    "neuroplayer_registry.py",
    "model_hub.py",
    "volunteer_trainer.py",
    "volunteer_worker.py",
    "export_neuroplayers_runtime.py",
    "atomic_io.py",
    "file_lock.py",
    "rating_scope.py",
    "game_config.py",
    "templates",
    "static",
    "locales",
    "desktop\installer.iss"
)

foreach ($RequiredPath in $RequiredPaths) {
    if (-not (Test-Path (Join-Path $ProjectRoot $RequiredPath))) {
        throw "Required project file or directory is missing: $RequiredPath"
    }
}

& $BuildPython -m compileall -q desktop_launcher.py web_server.py game_engine.py ai_simulation.py map_passability.py neuroplayer_runtime.py neuroplayer_registry.py model_hub.py volunteer_trainer.py volunteer_worker.py export_neuroplayers_runtime.py atomic_io.py file_lock.py rating_scope.py game_config.py
if ($LASTEXITCODE -ne 0) {
    throw "Python compile check failed."
}

Write-Host "[4/6] Exporting trained neuroplayers to safe NumPy runtime pack..." -ForegroundColor Cyan

$BundledNeuroDir = Join-Path $ProjectRoot "build\bundled_neuroplayers"
if (Test-Path $BundledNeuroDir) {
    Remove-Item -Recurse -Force $BundledNeuroDir
}
New-Item -ItemType Directory -Force -Path $BundledNeuroDir | Out-Null

& $BuildPython (Join-Path $ProjectRoot "export_neuroplayers_runtime.py") --output $BundledNeuroDir --dtype float16
if ($LASTEXITCODE -ne 0) {
    Write-Host "Warning: neuroplayer export skipped or failed; client will use fallback Tactical Bot until models sync." -ForegroundColor Yellow
}

Write-Host "[5/6] Building the bundled Windows application with PyInstaller..." -ForegroundColor Cyan

$PyInstallerArgs = @(
    "--noconfirm",
    "--clean",
    "--windowed",
    "--onedir",
    "--name", "AI Strategy",
    "--distpath", "dist",
    "--workpath", "build\pyinstaller",
    "--specpath", "build\spec",
    "--add-data", ((Join-Path $ProjectRoot "templates") + ";templates"),
    "--add-data", ((Join-Path $ProjectRoot "static") + ";static"),
    "--add-data", ((Join-Path $ProjectRoot "locales") + ";locales"),
    "--add-data", ($BundledNeuroDir + ";bundled_neuroplayers"),
    "--add-data", ((Join-Path $ProjectRoot "volunteer_worker.py") + ";."),
    "--add-data", ((Join-Path $ProjectRoot "hub_config.json") + ";."),
    "--exclude-module", "torch",
    "--exclude-module", "gymnasium",
    "--exclude-module", "stable_baselines3",
    "--exclude-module", "matplotlib",
    "--exclude-module", "ai_pool",
    "--exclude-module", "ai_strategist",
    "--collect-all", "webview",
    "--collect-all", "pythonnet",
    "--collect-all", "clr_loader",
    "--hidden-import", "webview.platforms.edgechromium",
    "--hidden-import", "pythonnet",
    "desktop_launcher.py"
)

& $BuildPython -m PyInstaller @PyInstallerArgs
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed."
}

$BuiltExe = Join-Path $ProjectRoot "dist\AI Strategy\AI Strategy.exe"
if (-not (Test-Path $BuiltExe)) {
    throw "PyInstaller reported success, but the expected executable was not found: $BuiltExe"
}

function Find-InnoSetupCompiler {
    if ($env:INNO_SETUP_ISCC -and (Test-Path $env:INNO_SETUP_ISCC)) {
        return $env:INNO_SETUP_ISCC
    }
    $Cmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($Cmd) {
        return $Cmd.Source
    }
    $RegRoots = @(
        "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup*",
        "HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup*",
        "HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup*"
    )
    foreach ($Pattern in $RegRoots) {
        $Keys = Get-ItemProperty -Path $Pattern -ErrorAction SilentlyContinue
        foreach ($Key in $Keys) {
            if ($Key.InstallLocation) {
                $Candidate = Join-Path $Key.InstallLocation "ISCC.exe"
                if (Test-Path $Candidate) {
                    return $Candidate
                }
            }
        }
    }
    $StandardCandidates = @(
        "$env:ProgramFiles\Inno Setup 7\ISCC.exe",
        "${env:ProgramFiles(x86)}\Inno Setup 7\ISCC.exe",
        "$env:LOCALAPPDATA\Programs\Inno Setup 7\ISCC.exe",
        "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
    )
    return ($StandardCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1)
}

if (-not $SkipInstaller) {
    Write-Host "[6/6] Building the Inno Setup installer..." -ForegroundColor Cyan

    $WebViewBootstrapper = Join-Path $PSScriptRoot "WebView2Bootstrapper.exe"

    if (-not (Test-Path $WebViewBootstrapper)) {
        Write-Host "Downloading Microsoft Edge WebView2 Evergreen Bootstrapper..." -ForegroundColor Yellow
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest `
            -Uri "https://go.microsoft.com/fwlink/p/?LinkId=2124703" `
            -OutFile $WebViewBootstrapper
    }

    $Signature = Get-AuthenticodeSignature -FilePath $WebViewBootstrapper
    if ($Signature.Status -ne "Valid" -or $Signature.SignerCertificate.Subject -notmatch "Microsoft") {
        throw "Downloaded WebView2 Bootstrapper failed Microsoft Authenticode signature verification."
    }

    $ISCCPath = Find-InnoSetupCompiler
    if (-not $ISCCPath) {
        throw "Inno Setup 6 or 7 was not found. Install Inno Setup, add ISCC.exe to PATH, or set INNO_SETUP_ISCC."
    }
    Write-Host "Using Inno Setup compiler: $ISCCPath" -ForegroundColor Green

    $OutputDirectory = Join-Path $PSScriptRoot "Output"
    New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null

    $ProjectRootDefine = '/dProjectRoot="' + $ProjectRoot + '"'
    $InstallerScript = Join-Path $PSScriptRoot "installer.iss"

    & $ISCCPath $ProjectRootDefine $InstallerScript
    if ($LASTEXITCODE -ne 0) {
        throw "Inno Setup compilation failed."
    }

    $InstallerPath = Join-Path $OutputDirectory "AI-Strategy-Setup-0.1.0-x64.exe"
    if (-not (Test-Path $InstallerPath)) {
        throw "Inno Setup reported success, but the expected installer was not found: $InstallerPath"
    }

    Write-Host "Installer created: $InstallerPath" -ForegroundColor Green
}
else {
    Write-Host "Installer step skipped because -SkipInstaller was specified." -ForegroundColor Yellow
}

Write-Host "Build completed. Application: dist\AI Strategy\AI Strategy.exe" -ForegroundColor Green
if (-not $SkipInstaller) {
    Write-Host "Installer: desktop\Output\AI-Strategy-Setup-0.1.0-x64.exe" -ForegroundColor Green
}
