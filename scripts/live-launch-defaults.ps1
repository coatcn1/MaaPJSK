# 开发版和便携版共用已验证的演出默认项。显式 0 在重启时保留单项回退。
$liveDefaults = @(Get-Content -LiteralPath (Join-Path $PSScriptRoot 'live-launch-defaults.txt') -Encoding UTF8 -ErrorAction Stop)
if (-not $liveDefaults.Count -or @($liveDefaults -cnotmatch '^MAAPJSK_[A-Z0-9_]+$').Count) {
    throw '演出默认项清单无效，请检查安装文件。'
}
foreach ($name in $liveDefaults) {
    if ([Environment]::GetEnvironmentVariable($name, 'Process') -ne '0') {
        [Environment]::SetEnvironmentVariable($name, '1', 'Process')
    }
}
