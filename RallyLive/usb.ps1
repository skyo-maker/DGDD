param([switch]$Update)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if (!(Test-Path -LiteralPath "ssh.local.json") -or !(Test-Path -LiteralPath "known_hosts")) {
    throw "请按 README.md 配置 ssh.local.json 和已核验的 known_hosts。"
}
$config = Get-Content -LiteralPath "ssh.local.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$port = [int]$config.port
if ($config.host -notmatch '\A[a-z0-9][a-z0-9.-]*\z' -or
    $config.user -notmatch '\A[a-z0-9_][a-z0-9_.-]*\z' -or
    $config.directory -notmatch '\A/[a-z0-9_./-]+\z' -or
    $port -lt 1 -or $port -gt 65535) {
    throw "请检查 ssh.local.json 中的主机名、用户名、绝对目录和端口。"
}
$adb = Join-Path $PSScriptRoot ".build\platform-tools\adb.exe"
if (!(Test-Path $adb)) { $adb = (Get-Command adb.exe).Source }
$devices = @(& $adb devices | Where-Object { $_ -match '^\S+\s+device$' })
if ($devices.Count -ne 1) { throw "请连接一部测试手机，开启 USB 调试，解锁并允许这台电脑调试。" }
$serial = ($devices[0] -split '\s+')[0]
Write-Host "已连接" (& $adb -s $serial shell getprop ro.product.model)
$installed = & $adb -s $serial shell pm path cn.rally.live
if (!$installed -or $Update) {
    & $adb -s $serial install -r --no-streaming "$PSScriptRoot\RallyLive.apk"
    if ($LASTEXITCODE) { throw "安装失败，请在手机上确认安装。" }
}
& $adb -s $serial reverse tcp:18443 tcp:18443
if ($LASTEXITCODE) { throw "USB 端口转发失败，请重新插拔数据线。" }
$active = [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
if ($active | Where-Object { $_.Port -eq 18443 }) {
    Write-Host "电脑的 18443 端口已在使用，USB 映射已刷新。已有弧线隧道时可直接在 App 点「样片测试」。"
    Write-Host "如果无法连接，请检查旧的隧道窗口或端口占用，然后重新运行。"
    exit 0
}
Write-Host "请在 SSH 提示处输入云服务器密码，输入时不会显示字符。本脚本不会保存密码。"
Write-Host "看到 READY 或 already running 后，请保留此窗口，在手机打开「弧线 Live」。按 Ctrl+C 关闭隧道。"
& ssh.exe -T -o "StrictHostKeyChecking=yes" -o "UserKnownHostsFile=known_hosts" -o "ExitOnForwardFailure=yes" -o "ServerAliveInterval=20" -o "ServerAliveCountMax=3" -o "ConnectTimeout=12" -L "127.0.0.1:18443:127.0.0.1:18443" -p $port "$($config.user)@$($config.host)" "cd $($config.directory) && bash run.sh --ensure && exec sleep infinity"
if ($LASTEXITCODE) { throw "隧道已关闭。若服务器重启或地址变动，请查阅 README.md。" }
