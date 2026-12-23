# Launch Nightperch (dev build) with all toolchains/caches inside .tools
. "$PSScriptRoot\env.ps1"
Set-Location $PSScriptRoot
cargo run --release
