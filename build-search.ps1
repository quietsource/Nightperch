# Puts the web search bundle together in dist\search: uv, a Python that uv manages, SearXNG and its
# dependencies, all pinned. Nothing is installed on the machine; downloads and caches stay in .tools.
# The installer ships dist\search as it is, so Nightperch needs nothing from the user's PC.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
. "$PSScriptRoot\env.ps1"

$uvVersion = '0.14.0'
$uvSha = '4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f'
$pyVersion = '3.12.16'
$searxng = '3d7dbb6a3d56a70ee3126750a152168a9baca078'

$work = "$PSScriptRoot\.tools\search-build"
$out = "$PSScriptRoot\dist\search"
$env:UV_CACHE_DIR = "$PSScriptRoot\.tools\uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "$work\python"
$env:UV_NO_CONFIG = '1'
New-Item -ItemType Directory -Force $work | Out-Null

function Get-Once($url, $file) {
    if (-not (Test-Path $file)) { Invoke-WebRequest $url -OutFile "$file.part" -UseBasicParsing; Move-Item "$file.part" $file }
}
function Invoke-Checked($exe) {
    & $exe @args
    if ($LASTEXITCODE -ne 0) { throw "$exe failed ($LASTEXITCODE)" }
}

Get-Once "https://github.com/astral-sh/uv/releases/download/$uvVersion/uv-x86_64-pc-windows-msvc.zip" "$work\uv-$uvVersion.zip"
$got = (Get-FileHash "$work\uv-$uvVersion.zip" -Algorithm SHA256).Hash
if ($got -ne $uvSha) { throw "uv download does not match its checksum: $got" }
Get-Once "https://github.com/searxng/searxng/archive/$searxng.zip" "$work\searxng-$searxng.zip"

if (Test-Path $out) { Remove-Item $out -Recurse -Force }
New-Item -ItemType Directory -Force $out | Out-Null
Expand-Archive "$work\uv-$uvVersion.zip" "$work\uv-$uvVersion" -Force
Copy-Item "$work\uv-$uvVersion\uv.exe" $out
$uv = "$out\uv.exe"

Invoke-Checked $uv python install $pyVersion --no-bin --no-registry
$py = "$work\python\cpython-$pyVersion-windows-x86_64-none"
Copy-Item $py "$out\python" -Recurse
# parts of Python a server never touches
foreach ($d in 'include', 'libs', 'Scripts', 'tcl', 'Lib\test', 'Lib\idlelib', 'Lib\tkinter', 'Lib\turtledemo', 'Lib\ensurepip', 'Lib\site-packages') {
    if (Test-Path "$out\python\$d") { Remove-Item "$out\python\$d" -Recurse -Force }
}

Invoke-Checked $uv pip install --python "$out\python\python.exe" --target "$out\site" --only-binary :all: -r "$PSScriptRoot\assets\search\requirements.lock"
if (Test-Path "$out\site\bin") { Remove-Item "$out\site\bin" -Recurse -Force }

if (Test-Path "$work\src") { Remove-Item "$work\src" -Recurse -Force }
New-Item -ItemType Directory -Force "$work\src" | Out-Null
# only what runs; tar because the archive holds paths too long for Expand-Archive
Invoke-Checked "$env:SystemRoot\System32\tar.exe" -xf "$work\searxng-$searxng.zip" -C "$work\src" "searxng-$searxng/searx" "searxng-$searxng/LICENSE"
$src = "$work\src\searxng-$searxng"
New-Item -ItemType Directory -Force "$out\searxng" | Out-Null
Copy-Item "$src\searx" "$out\searxng\searx" -Recurse
Copy-Item "$src\LICENSE" "$out\searxng\LICENSE"
# without this SearXNG asks git for its version
$frozen = @"
VERSION_STRING = "1.0.0+$($searxng.Substring(0, 9))"
VERSION_TAG = "1.0.0+$($searxng.Substring(0, 9))"
DOCKER_TAG = "none"
GIT_URL = "https://github.com/searxng/searxng"
GIT_BRANCH = "master"
"@
[IO.File]::WriteAllText("$out\searxng\searx\version_frozen.py", $frozen)

Copy-Item "$PSScriptRoot\assets\search\serve.py", "$PSScriptRoot\assets\search\settings.yml" $out
Get-ChildItem $out -Recurse -Directory -Filter '__pycache__' | ForEach-Object { if (Test-Path $_.FullName) { Remove-Item $_.FullName -Recurse -Force } }

$size = (Get-ChildItem $out -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
"dist\search ready ({0:N0} MB)" -f $size
