# Builds the APK without Gradle: cargo (native library), javac, d8, aapt2, zipalign, apksigner.
# Needs the Android SDK and NDK, a JDK, Python with lief (pip install lief), and llama.cpp's Android build unpacked in ../.tools/android.
param([string]$abi = 'arm64-v8a', [string]$triple = 'aarch64-linux-android', [string]$llama = "$PSScriptRoot\..\.tools\android\llama-arm64")
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
# optional: a local file that points ANDROID_SDK, ANDROID_NDK_HOME, JAVA_HOME, CARGO_HOME and CARGO_TARGET_DIR somewhere else
if (Test-Path "$root\.tools\android-env.ps1") { . "$root\.tools\android-env.ps1" }
$bt = "$env:ANDROID_SDK\build-tools\35.0.0"
$platform = "$env:ANDROID_SDK\platforms\android-35\android.jar"
$work = "$root\.tools\apk\$abi"
$java = "$env:JAVA_HOME\bin"
function Invoke-Step($what, $exe, $arguments) {
  & $exe @arguments
  if ($LASTEXITCODE -ne 0) { throw "$what failed ($LASTEXITCODE)" }
}
if (Test-Path $work) { Remove-Item -Recurse -Force $work }
New-Item -ItemType Directory -Force "$work\classes", "$work\dex", "$work\gen", "$work\lib\$abi", "$root\dist" | Out-Null

Set-Location $PSScriptRoot
$ErrorActionPreference = 'Continue'
cargo build --release --target $triple
if ($LASTEXITCODE -ne 0) { throw 'cargo failed' }
$ErrorActionPreference = 'Stop'

$libs = "$work\lib\$abi"
Copy-Item "$env:CARGO_TARGET_DIR\$triple\release\libnightperch_mobile.so" $libs
$server = Get-ChildItem $llama -Directory | Select-Object -First 1
Copy-Item "$($server.FullName)\llama-server" "$libs\libllamaserver.so"
foreach ($f in 'libllama-server-impl.so', 'libllama-common.so', 'libllama.so', 'libmtmd.so', 'libggml.so', 'libggml-base.so') {
  Copy-Item "$($server.FullName)\$f" $libs
}
Copy-Item "$($server.FullName)\libggml-cpu*.so" $libs
$strip = "$env:ANDROID_NDK_HOME\toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-strip.exe"
Get-ChildItem $libs -Filter *.so | ForEach-Object { Invoke-Step 'strip' $strip @('--strip-unneeded', $_.FullName) }
# llama.cpp's parts find each other beside themselves ($ORIGIN) instead of relying on LD_LIBRARY_PATH
$env:PYTHONPATH = "$root\.tools\pylib\lief"
$parts = @(Get-ChildItem $libs -Filter *.so | Where-Object Name -ne 'libnightperch_mobile.so' | ForEach-Object FullName)
Invoke-Step 'rpath' 'python' (@("$PSScriptRoot\rpath.py") + $parts)

# a library built for another processor installs fine and then crashes at launch: stop here instead
$machine = @{ 'arm64-v8a' = 183; 'x86_64' = 62 }[$abi]
foreach ($f in Get-ChildItem $libs -Filter *.so) {
  $head = New-Object byte[] 20
  $stream = [IO.File]::OpenRead($f.FullName)
  [void]$stream.Read($head, 0, 20)
  $stream.Close()
  if ([BitConverter]::ToUInt16($head, 18) -ne $machine) { throw "$($f.Name) is not built for $abi" }
}

$iced = Get-ChildItem "$env:CARGO_HOME\git\checkouts" -Directory -Filter 'iced_android-*' | Select-Object -First 1
$iced = (Get-ChildItem $iced.FullName -Directory | Select-Object -First 1).FullName

Invoke-Step 'aapt2 compile' "$bt\aapt2.exe" @('compile', '--dir', "$PSScriptRoot\res", '-o', "$work\res.zip")
Invoke-Step 'aapt2 link' "$bt\aapt2.exe" @('link', '-I', $platform, '--manifest', "$PSScriptRoot\AndroidManifest.xml", '-o', "$work\base.apk", '--java', "$work\gen", "$work\res.zip")

$sources = @(Get-ChildItem -Recurse "$PSScriptRoot\java", "$iced\java", "$work\gen" -Filter *.java | ForEach-Object FullName)
Invoke-Step 'javac' "$java\javac.exe" (@('-encoding', 'utf-8', '-nowarn', '--release', '11', '-classpath', $platform, '-d', "$work\classes") + $sources)
Invoke-Step 'jar' "$java\jar.exe" @('cf', "$work\classes.jar", '-C', "$work\classes", '.')
Invoke-Step 'd8' "$java\java.exe" @('-cp', "$bt\lib\d8.jar", 'com.android.tools.r8.D8', '--release', '--min-api', '30', '--lib', $platform, '--output', "$work\dex", "$work\classes.jar")

Copy-Item "$work\base.apk" "$work\unsigned.apk"
Invoke-Step 'add dex' "$java\jar.exe" @('uf', "$work\unsigned.apk", '-C', "$work\dex", 'classes.dex')
Invoke-Step 'add libs' "$java\jar.exe" @('uf', "$work\unsigned.apk", '-C', $work, 'lib')
Invoke-Step 'zipalign' "$bt\zipalign.exe" @('-f', '-p', '4', "$work\unsigned.apk", "$work\aligned.apk")

# a signing key of this machine's own; keep it, updates must be signed with the same one
$key = "$root\.tools\android\nightperch.keystore"
$pass = "$root\.tools\android\keystore-password"
if (-not (Test-Path $key)) {
  [IO.File]::WriteAllText($pass, [Guid]::NewGuid().ToString('N'))
  Invoke-Step 'keytool' "$java\keytool.exe" @('-genkeypair', '-keystore', $key, '-alias', 'nightperch', '-keyalg', 'RSA', '-keysize', '3072', '-validity', '10000', '-dname', 'CN=quietsource', '-storepass:file', $pass, '-keypass:file', $pass)
}
$suffix = if ($abi -eq 'arm64-v8a') { '' } else { "-$abi" }
$out = "$root\dist\Nightperch-Mobile-0.7.0$suffix.apk"
Invoke-Step 'sign' "$java\java.exe" @('-jar', "$bt\lib\apksigner.jar", 'sign', '--ks', $key, '--ks-key-alias', 'nightperch', '--ks-pass', "file:$pass", '--out', $out, "$work\aligned.apk")
Invoke-Step 'verify' "$java\java.exe" @('-jar', "$bt\lib\apksigner.jar", 'verify', $out)
"Built $out ($([Math]::Round((Get-Item $out).Length / 1MB, 1)) MB)"
