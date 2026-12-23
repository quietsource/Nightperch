. "$PSScriptRoot\env.ps1"
Set-Location $PSScriptRoot
cargo build @args 2>&1 | Out-String -Width 200
