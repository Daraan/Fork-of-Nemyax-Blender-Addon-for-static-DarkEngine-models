# Build wheel + extension zip, then install and run the smoke test headless in each Blender.
# Each Blender gets a fresh isolated user dir via BLENDER_USER_RESOURCES; real config is never touched.
param(
    [string[]]$Blenders = @(
        "C:\Users\DanielSperber\tools\blender\4.5.18\blender-4.5.18-windows-x64\blender.exe",
        "C:\Users\DanielSperber\tools\blender\5.3.1\blender-5.3.1-windows-x64\blender.exe"
    ),
    [string]$IsolatedRoot = "$env:TEMP\wheel_smoke_blender"
)
# no global ErrorActionPreference=Stop: PS 5.1 turns native stderr into terminating errors when redirected
$here = $PSScriptRoot

function Assert-Exit($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed with exit code $LASTEXITCODE" } }

# 1. wheel (gnu toolchain workaround: link the real python3.lib instead of raw-dylib, see README)
$py = uv python find 3.11; Assert-Exit "uv python find"
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
$env:PYO3_USE_RAW_DYLIB = "0"
$env:PYO3_CROSS_LIB_DIR = Join-Path (Split-Path $py) "libs"
maturin build --release -i $py --manifest-path "$here\Cargo.toml"; Assert-Exit "maturin build"
$whl = Get-Item "$here\target\wheels\wheel_smoke-0.1.0-cp311-abi3-win_amd64.whl" -ErrorAction Stop
New-Item -ItemType Directory -Force "$here\extension\wheels" | Out-Null
Copy-Item $whl.FullName "$here\extension\wheels\" -Force

# 2. extension zip, built by the oldest supported Blender
$dist = New-Item -ItemType Directory -Force "$here\dist"
$env:BLENDER_USER_RESOURCES = Join-Path $IsolatedRoot "build"
& $Blenders[0] --command extension build --source-dir "$here\extension" --output-dir $dist.FullName; Assert-Exit "extension build"
$zip = Get-Item "$($dist.FullName)\wheel_smoke_ext-0.1.0.zip" -ErrorAction Stop
Write-Host "ZIP: $($zip.FullName)"

# 3. per Blender: fresh isolated user dir, install-file + enable, run smoke test (no --factory-startup, so prefs load)
foreach ($b in $Blenders) {
    $ver = Split-Path (Split-Path $b) -Leaf
    $env:BLENDER_USER_RESOURCES = Join-Path $IsolatedRoot $ver
    if (Test-Path $env:BLENDER_USER_RESOURCES) { Remove-Item -Recurse -Force $env:BLENDER_USER_RESOURCES }
    Write-Host "=== $ver  BLENDER_USER_RESOURCES=$env:BLENDER_USER_RESOURCES"
    & $b --command extension validate $zip.FullName; Assert-Exit "extension validate ($ver)"
    & $b --command extension install-file -r user_default -e $zip.FullName; Assert-Exit "install-file ($ver)"
    & $b -b --python-exit-code 1 --python "$here\smoke_test.py"; Assert-Exit "smoke test ($ver)"
}
Remove-Item Env:\BLENDER_USER_RESOURCES
