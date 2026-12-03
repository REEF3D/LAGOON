# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
#
# The standalone LAGOON for Windows (x64), from PowerShell in the repository:
#
#   powershell -ExecutionPolicy Bypass -File packaging\windows\build_exe.ps1
#
# makes, in dist-win\ (not dist\, where the Python packages go):
#   LAGOON-<version>-windows-x64.zip          the folder: unpack, run LAGOON.exe
#   LAGOON-<version>-windows-x64-setup.exe    the installer, if Inno Setup's iscc is
#                                             found (winget install JRSoftware.InnoSetup)
# It needs uv (https://docs.astral.sh/uv/: winget install astral-sh.uv).
#
# The programs are not signed: Windows SmartScreen warns the first time a downloaded
# copy starts ("More info" > "Run anyway"). Signing needs a code-signing certificate.
param(
    [switch]$NoInstaller  # the zip alone
)
$ErrorActionPreference = "Stop"

function Say($text) { Write-Host "`n== $text" }
function Run {
    # a program's failure stops the script (PowerShell only stops on its own errors)
    # @(...) keeps a single argument an array: splatting a lone string would pass
    # its characters one by one ("--version" became "- - v e r s i o n")
    $exe = $args[0]
    $rest = @($args | Select-Object -Skip 1)
    & $exe @rest
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $exe $rest" }
}

$Here = $PSScriptRoot
$Root = (Resolve-Path "$Here\..\..").Path
$Version = ([regex]::Match(
    (Get-Content "$Root\src\lagoonviz\__init__.py" -Raw), '(?m)^__version__ = "([^"]+)"'
)).Groups[1].Value
$Build = "$Root\build\windows"
$Dist = "$Root\dist-win"
$Name = "LAGOON-$Version-windows-x64"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is needed: winget install astral-sh.uv (or https://docs.astral.sh/uv/)"
}

Say "LAGOON $Version for Windows (x64)"
if (Test-Path $Build) { Remove-Item -Recurse -Force $Build }
New-Item -ItemType Directory -Force -Path $Build, $Dist | Out-Null

Say "a clean environment with what the program needs (no test or docs tools)"
Run uv venv --quiet --python 3.12 "$Build\venv"
$Py = "$Build\venv\Scripts\python.exe"
Run uv pip install --quiet --python $Py "$Root\lagoon-format" "$Root" "pyinstaller>=6.10"

Say "the icon"
Run $Py "$Here\make_icon.py" "$Root\logo\icon_dark.png" "$Build\LAGOON.ico"

Say "the programs (PyInstaller)"
$env:LAGOON_ICON = "$Build\LAGOON.ico"
$env:LAGOON_BUILD_DIR = $Build
Run $Py -m PyInstaller --noconfirm --clean --log-level WARN `
    --distpath "$Build\dist" --workpath "$Build\work" "$Here\LAGOON.spec"
$App = "$Build\dist\LAGOON"
$Cli = "$App\lagoon-cli.exe"
foreach ($exe in "$App\LAGOON.exe", $Cli) {
    if (-not (Test-Path $exe)) { throw "missing: $exe" }
}

Say "checks: the program runs, converts and renders a small run on its own"
Run $Cli --version
$Case = "$Build\check-run"
Run $Py -c "import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; from reef3d_fixtures import make_run; make_run(Path(sys.argv[2]), frames=3, print_interval=0.5, series=True)" "$Root\tests" $Case
Run $Cli convert $Case --out "$Build\check.lagoon"
if (-not (Test-Path "$Build\check.lagoon")) { throw "the program wrote no store" }
& $Cli render $Case "$Build\check.png" --size 320x180
if ($LASTEXITCODE -ne 0 -or -not (Test-Path "$Build\check.png")) {
    # a machine without a GPU (a CI runner) may have no adapter at all: the same
    # condition under which the render tests skip; with one, a failure is real
    $ErrorActionPreference = "Continue"  # its stderr is no error of this script
    $adapter = & $Py -c "import wgpu; r = getattr(wgpu.gpu, 'request_adapter_sync', None) or wgpu.gpu.request_adapter; print('yes' if r(power_preference='high-performance') else 'no')" 2>$null
    $ErrorActionPreference = "Stop"
    if ($adapter -eq "yes") { throw "the program drew no picture" }
    Write-Warning "no GPU adapter on this machine: the render check is skipped"
}
foreach ($part in "lagoonviz\render\blender_cycles.py",
                  "lagoonviz\render\assets\sea_clear_sky.hdr",
                  "imageio_ffmpeg\binaries") {
    $found = Get-ChildItem -Recurse -Path $App -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -like "*$part*" } | Select-Object -First 1
    if (-not $found) { throw "missing in the program: $part" }
}

Say "the zip"
$Zip = "$Dist\$Name.zip"
if (Test-Path $Zip) { Remove-Item -Force $Zip }
# the zip holds a folder LAGOON\ with the programs in it
Compress-Archive -Path $App -DestinationPath $Zip -CompressionLevel Optimal

if (-not $NoInstaller) {
    $Iscc = (Get-Command iscc -ErrorAction SilentlyContinue).Source
    if (-not $Iscc) {
        $Iscc = @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
                  "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
                  "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe") |
            Where-Object { Test-Path $_ } | Select-Object -First 1
    }
    if ($Iscc) {
        Say "the installer (Inno Setup)"
        Run $Iscc /Q "/DAppVersion=$Version" "/DSourceDir=$App" `
            "/DIconFile=$Build\LAGOON.ico" "/DOutputDir=$Dist" "$Here\LAGOON.iss"
    } else {
        Write-Warning "Inno Setup not found: no installer (winget install JRSoftware.InnoSetup)"
    }
}

Say "done"
Get-ChildItem $Dist -Filter "$Name*" | ForEach-Object {
    "{0,8:N0} MB  {1}" -f ($_.Length / 1MB), $_.FullName
}
