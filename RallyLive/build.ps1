param(
    [string]$Jdk = (Get-ChildItem "$PSScriptRoot\.build\jdk-17*" -Directory | Select-Object -First 1).FullName,
    [string]$Tools = "$PSScriptRoot\.build\android-15",
    [string]$Platform = "$PSScriptRoot\.build\android-35\android.jar"
)
$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:JAVA_HOME=$Jdk
$java="$Jdk\bin\java.exe"
function Invoke-AndroidBuildTool {
    $command,$arguments=$args
    & $command @arguments
    if ($LASTEXITCODE -ne 0) {throw "$command failed with exit $LASTEXITCODE"}
}
$dir=".build\build-"+[guid]::NewGuid().ToString("N").Substring(0,8)
New-Item -ItemType Directory -Path "$dir\classes","$dir\dex" | Out-Null
$key=(Get-Content -LiteralPath stream.key -Raw).Trim()
if ($key -notmatch '^[a-f0-9]{48}$') {throw "Missing app pairing key"}
"package cn.rally.live; final class Pairing { static final String KEY = ""$key""; }" | Set-Content "$dir\Pairing.java" -Encoding ascii
Invoke-AndroidBuildTool "$Tools\aapt.exe" @("package","-f","-M","android\AndroidManifest.xml","-A","assets","-S","android\res","-I",$Platform,"-F","$dir\base.apk","--version-code","2","--version-name","0.2.0","-0","mjpg")
$files=(Get-ChildItem android\*.java).FullName
Invoke-AndroidBuildTool "$Jdk\bin\javac.exe" (@("-encoding","UTF-8","-source","8","-target","8","-bootclasspath","$Tools\core-lambda-stubs.jar;$Platform","-d","$dir\classes","$dir\Pairing.java")+$files)
Invoke-AndroidBuildTool "$Jdk\bin\jar.exe" @("cf","$dir\app.jar","-C","$dir\classes",".")
Invoke-AndroidBuildTool $java @("-cp","$Tools\lib\d8.jar","com.android.tools.r8.D8","--lib",$Platform,"--min-api","28","--output","$dir\dex","$dir\app.jar")
Add-Type -AssemblyName System.IO.Compression.FileSystem
$apk=[IO.Compression.ZipFile]::Open((Resolve-Path "$dir\base.apk").Path,"Update")
try {
    [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($apk,(Resolve-Path "$dir\dex\classes.dex").Path,"classes.dex","NoCompression") | Out-Null
} finally {$apk.Dispose()}
Invoke-AndroidBuildTool "$Tools\zipalign.exe" @("-f","4","$dir\base.apk","$dir\aligned.apk")
$passFile = ".build\test.pass"
if (!(Test-Path -LiteralPath $passFile)) {
    if (Test-Path -LiteralPath ".build\test.jks") {
        throw "Missing .build/test.pass for the existing debug keystore."
    }
    $bytes = New-Object byte[] 24
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    [Convert]::ToBase64String($bytes) | Set-Content -LiteralPath $passFile -Encoding ascii
}
if (!(Test-Path .build\test.jks)) {
    Invoke-AndroidBuildTool "$Jdk\bin\keytool.exe" @("-genkeypair","-keystore",".build\test.jks","-keyalg","RSA","-keysize","2048","-alias","debug","-validity","3650","-storepass:file",$passFile,"-keypass:file",$passFile,"-dname","CN=RallyLive Debug")
}
Invoke-AndroidBuildTool $java @("-jar","$Tools\lib\apksigner.jar","sign","--ks",".build\test.jks","--ks-pass","file:$passFile","--out","RallyLive.apk","$dir\aligned.apk")
Invoke-AndroidBuildTool $java @("-jar","$Tools\lib\apksigner.jar","verify","--verbose","RallyLive.apk")
Get-Item RallyLive.apk | Select-Object FullName,Length
