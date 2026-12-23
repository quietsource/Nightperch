$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$t = Join-Path $root '.tools'
$env:RUSTUP_HOME = "$t\rustup"
$env:CARGO_HOME = "$t\cargo"
$env:CARGO_TARGET_DIR = "$t\target"
$env:TEMP = "$t\tmp"; $env:TMP = "$t\tmp"
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
$env:NIGHTPERCH_HOME = "$t\data"
$env:PATH = "$t\cargo\bin;" + $env:PATH
