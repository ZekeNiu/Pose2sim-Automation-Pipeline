# Local Windows build. Keep SDKs and caches under MotionLab-Local and signing outside the workspace.
[CmdletBinding()]
param(
    [string]$Tools = (Join-Path $PSScriptRoot '..\MotionLab-Local\build\android'),
    [switch]$Offline
)
$ErrorActionPreference = 'Stop'
$base = (Resolve-Path -LiteralPath $Tools).Path
$jdk = Get-ChildItem -LiteralPath $base -Directory -Filter 'zulu*-jdk17*' | Select-Object -First 1
if ($jdk) { $env:JAVA_HOME = $jdk.FullName }
if (-not $env:JAVA_HOME) { throw 'Set JAVA_HOME to a JDK 17 installation.' }
if (Test-Path -LiteralPath "$base\sdk") { $env:ANDROID_HOME = "$base\sdk" }
$env:ANDROID_USER_HOME = "$base\android-home"
$env:GRADLE_USER_HOME = "$base\gradle-home"
$env:Path = "$env:JAVA_HOME\bin;$base\gradle-8.13\bin;$env:Path"
$gradleArgs = @('-p', $PSScriptRoot, ':app:testDebugUnitTest', ':app:assembleRelease', '--console=plain')
if ($Offline) { $gradleArgs += '--offline' }
& gradle.bat @gradleArgs
if ($LASTEXITCODE) { throw 'Android build failed.' }

$unsigned = Join-Path $PSScriptRoot 'app\build\outputs\apk\release\app-release-unsigned.apk'
$version = (Get-Content -Raw (Join-Path (Split-Path $unsigned) 'output-metadata.json') | ConvertFrom-Json).elements[0].versionName
if ($version -notmatch '^\d+\.\d+\.\d+$') { throw 'Invalid APK version.' }
$delivery = Join-Path $PSScriptRoot "..\MotionLab-Local\deliveries\MotionLab_$version"
$null = New-Item -ItemType Directory -Force -Path $delivery
$apk = Join-Path $delivery "MotionLab-Capture-$version.apk"
$privateDir = Join-Path $env:LOCALAPPDATA 'MotionLab\signing'
$null = New-Item -ItemType Directory -Force -Path $privateDir
$store = Join-Path $privateDir 'capture.p12'
$record = Join-Path $privateDir 'capture.dpapi'
$sign = Join-Path $env:ANDROID_HOME 'build-tools\35.0.0\apksigner.bat'
$fingerprint = Join-Path $privateDir 'certificate.sha256'
$new = -not (Test-Path -LiteralPath $store)
if ($new -ne (-not (Test-Path -LiteralPath $record)) -or ($new -and (Test-Path -LiteralPath $fingerprint))) {
    throw 'Signing materials incomplete. Restore the original key and DPAPI file before continuing.'
}
try {
    if ($new) {
        $bytes = [byte[]]::new(36)
        $generator = [Security.Cryptography.RandomNumberGenerator]::Create()
        try { $generator.GetBytes($bytes) } finally { $generator.Dispose() }
        $env:ML_SIGN_PASSWORD = [Convert]::ToBase64String($bytes)
        ConvertTo-SecureString $env:ML_SIGN_PASSWORD -AsPlainText -Force |
            ConvertFrom-SecureString | Set-Content -LiteralPath $record -Encoding ascii
        & keytool.exe -genkeypair -keystore $store -storetype PKCS12 -alias motionlab -keyalg RSA -keysize 3072 -validity 12000 -dname 'CN=MotionLab Local Capture' -storepass:env ML_SIGN_PASSWORD
        if ($LASTEXITCODE) { throw 'Key generation failed.' }
    } else {
        $secret = Get-Content -LiteralPath $record | ConvertTo-SecureString
        $env:ML_SIGN_PASSWORD = [Net.NetworkCredential]::new('', $secret).Password
    }
    $candidate = Join-Path $base 'signed.apk'
    & $sign sign --ks $store --ks-key-alias motionlab --ks-pass env:ML_SIGN_PASSWORD --v4-signing-enabled false --out $candidate $unsigned
    if ($LASTEXITCODE) { throw 'Could not sign APK.' }
    $report = & $sign verify --verbose --print-certs $candidate
    if ($LASTEXITCODE) { throw 'Signature verification failed.' }
    $report
    $found = [regex]::Match(($report -join "`n"), 'certificate SHA-256 digest: ([0-9a-fA-F]{64})').Groups[1].Value
    if (-not $found -or ((Test-Path -LiteralPath $fingerprint) -and (Get-Content -LiteralPath $fingerprint) -ne $found)) {
        throw 'Unexpected signing identity.'
    }
    $found | Set-Content -LiteralPath $fingerprint -Encoding ascii
    Copy-Item -LiteralPath $candidate -Destination $apk -Force
    $hash = (Get-FileHash -LiteralPath $apk -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $(Split-Path -Leaf $apk)" | Set-Content -LiteralPath "$apk.sha256" -Encoding ascii
    Get-Item -LiteralPath $apk | Select-Object Name, Length
} finally {
    Remove-Item Env:\ML_SIGN_PASSWORD -ErrorAction SilentlyContinue
}
