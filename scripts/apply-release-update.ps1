param([Parameter(Mandatory=$true)][string]$Plan, [Parameter(Mandatory=$true)][int]$ParentId)
$ErrorActionPreference = 'Stop'
$planDirectory = Split-Path -Parent $Plan
try {
    $updatePlan = Get-Content -LiteralPath $Plan -Raw -Encoding UTF8 | ConvertFrom-Json
    $packageRoot = [IO.Path]::GetFullPath($updatePlan.root)
    $pythonExe = Join-Path $packageRoot 'runtime\python\python.exe'
    $parent = Get-Process -Id $ParentId -ErrorAction SilentlyContinue
    if ($parent -and -not $parent.WaitForExit(60000)) { throw 'MaaPJSK 未退出，未写入更新。' }
    # 仅观察本安装目录的进程；不结束其他程序，Agent 未退出时禁止覆盖。
    $deadline = [DateTime]::UtcNow.AddSeconds(30)
    do {
        $active = @(Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and $_.ExecutablePath -and $_.ExecutablePath.StartsWith($packageRoot + '\', [StringComparison]::OrdinalIgnoreCase) })
        if ($active.Count -eq 0) { break }
        Start-Sleep -Milliseconds 250
    } while ([DateTime]::UtcNow -lt $deadline)
    if ($active.Count -gt 0) { throw '本安装目录还有运行中的 GUI 或 Agent，未写入更新。' }
    $helper = Join-Path $planDirectory 'release_update.py'
    $applyError = Join-Path $planDirectory 'apply-stderr.txt'
    $apply = Start-Process -FilePath $pythonExe -ArgumentList @('-X','utf8',('"' + $helper + '"'),'apply','--plan',('"' + $Plan + '"')) -WorkingDirectory $planDirectory -RedirectStandardError $applyError -PassThru -Wait -WindowStyle Hidden
    if ($apply.ExitCode -ne 0) {
        $reason = Get-Content -LiteralPath $applyError -Encoding UTF8 -Tail 1
        throw "应用发行更新失败（$($apply.ExitCode)）。$reason"
    }
    Remove-Item -LiteralPath $applyError -ErrorAction SilentlyContinue
    Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',('"' + (Join-Path $packageRoot 'scripts\start-release.ps1') + '"')) -WorkingDirectory $packageRoot -WindowStyle Hidden
} catch {
    $_.Exception.Message | Set-Content -LiteralPath (Join-Path $planDirectory 'update-error.txt') -Encoding UTF8
    throw
}
