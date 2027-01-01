param(
    [string]$MfaSource,
    [string]$RuntimeSource,
    [switch]$ReleasePackage,
    [string]$PublishOutput
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $projectRoot
if (-not $MfaSource) { $MfaSource = Join-Path $workspaceRoot 'MFAAvalonia' }
if (-not $RuntimeSource) { $RuntimeSource = Join-Path $workspaceRoot '.tools\MFAAvalonia' }
$stockLibrary = Join-Path $RuntimeSource 'libs\MFAAvalonia.Core.dll'
if (-not (Test-Path -LiteralPath $stockLibrary)) { throw "缺少通用 MFA 的 Core 库：$stockLibrary" }
$outputRoot = Join-Path $projectRoot '.local\chart-settings'
New-Item -ItemType Directory -Force -Path $outputRoot | Out-Null
# 离屏测试复用开发版工程。发行构建单独导出，让上游工程自行写入的 bin 和 obj 也随临时目录回收。
$staging = Join-Path $outputRoot ([IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $staging | Out-Null
try {
$archive = Join-Path $staging 'source.zip'
git -C $MfaSource archive --format=zip "--output=$archive" v2.12.0
if ($LASTEXITCODE -ne 0) { throw '无法导出 MFA v2.12.0 源码' }
$sourceRoot = if ($ReleasePackage) { Join-Path $staging 'source' } else { Join-Path $outputRoot 'source' }
if (Test-Path -LiteralPath $sourceRoot) {
    $old = Get-Item -LiteralPath $sourceRoot -Force
    if ($old.FullName -ne (Join-Path $projectRoot '.local\chart-settings\source') -or ($old.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw '拒绝清理项目导出目录之外的路径'
    }
    Remove-Item -LiteralPath $old.FullName -Recurse -Force
}
Expand-Archive -LiteralPath $archive -DestinationPath $sourceRoot

# 桌面宿主和窗口、托盘共用导出目录中的同一份多尺寸图标。
$projectIcon = Join-Path $projectRoot 'mfa-chart-ui\MaaPJSK.ico'
Copy-Item -LiteralPath $projectIcon -Destination (Join-Path $sourceRoot 'MFAAvalonia\Assets\logo.ico') -Force
$modelTarget = Join-Path $sourceRoot 'MFAAvalonia\ViewModels\UsersControls\Settings'
$viewTarget = Join-Path $sourceRoot 'MFAAvalonia\Views\UserControls\Settings'
foreach ($name in @('ChartCatalogSettingsUserControlModel.cs', 'PerformanceSettingsUserControlModel.cs')) {
    Copy-Item -LiteralPath (Join-Path $projectRoot "mfa-chart-ui\$name") -Destination $modelTarget -Force
}
foreach ($name in @('ChartCatalogSettingsUserControl.axaml', 'ChartCatalogSettingsUserControl.axaml.cs', 'PerformanceSettingsUserControl.axaml', 'PerformanceSettingsUserControl.axaml.cs')) {
    Copy-Item -LiteralPath (Join-Path $projectRoot "mfa-chart-ui\$name") -Destination $viewTarget -Force
}
Copy-Item -LiteralPath (Join-Path $projectRoot 'mfa-chart-ui\MaaPjskTaskStatus.cs') -Destination (Join-Path $sourceRoot 'MFAAvalonia\Extensions\MaaFW') -Force
Copy-Item -LiteralPath (Join-Path $projectRoot 'mfa-chart-ui\MaaPjskMuMuShutdown.cs') -Destination (Join-Path $sourceRoot 'MFAAvalonia\Extensions\MaaFW') -Force
Copy-Item -LiteralPath (Join-Path $projectRoot 'mfa-chart-ui\MaaPjskMuMuQueue.cs') -Destination (Join-Path $sourceRoot 'MFAAvalonia\Extensions\MaaFW') -Force
Copy-Item -LiteralPath (Join-Path $projectRoot 'mfa-chart-ui\MaaPjskScreenshotPreflight.cs') -Destination (Join-Path $sourceRoot 'MFAAvalonia\Extensions\MaaFW') -Force
Copy-Item -LiteralPath (Join-Path $projectRoot 'mfa-chart-ui\SystemSleepHelper.cs') -Destination (Join-Path $sourceRoot 'MFAAvalonia\Helper') -Force
foreach ($name in @('MaaPjskReleaseUpdate.cs', 'MaaPjskReleaseDownload.cs')) {
    Copy-Item -LiteralPath (Join-Path $projectRoot "mfa-chart-ui\$name") -Destination (Join-Path $sourceRoot 'MFAAvalonia\Helper') -Force
}

# 便携包全部更新入口由项目校验器接管；没有清单的开发版继续使用原上游流程。
$versionPath = Join-Path $sourceRoot 'MFAAvalonia\Helper\VersionChecker.cs'
$versionSource = [IO.File]::ReadAllText($versionPath)
$updateEntries = @{
    'public static async Task CheckForResourceUpdatesAsync\(bool isGithub = true\)\s*\{' = 'if (MaaPjskReleaseUpdate.IsPortable) { await MaaPjskReleaseUpdate.CheckAsync(); return; }'
    'public static async Task CheckForMFAUpdatesAsync\(bool isGithub = true\)\s*\{' = 'if (MaaPjskReleaseUpdate.IsPortable) { await MaaPjskReleaseUpdate.CheckAsync(); return; }'
    'public async static Task UpdateResource\(bool isGithub = true, bool closeDialog = false, bool noDialog = false, Action action = null, string currentVersion = "", string\? localPackagePath = null\)\s*\{' = 'if (MaaPjskReleaseUpdate.IsPortable) { await MaaPjskReleaseUpdate.UpdateAsync(localPackagePath, action); return; }'
    'public async static Task UpdateMFA\(bool isGithub, bool noDialog = false\)\s*\{' = 'if (MaaPjskReleaseUpdate.IsPortable) { await MaaPjskReleaseUpdate.UpdateAsync(); return; }'
    'public async static Task UpdateMaaFw\(\)\s*\{' = 'if (MaaPjskReleaseUpdate.IsPortable) { await MaaPjskReleaseUpdate.UpdateAsync(); return; }'
    'public static void CheckForCDK\(bool isGithub = true\)\s*\{' = 'if (MaaPjskReleaseUpdate.IsPortable) return;'
}
foreach ($pattern in $updateEntries.Keys) {
    if ([regex]::Matches($versionSource, $pattern).Count -ne 1) { throw '固定 MFA 更新入口不匹配，禁止生成可绕过保护的包。' }
    $versionSource = [regex]::Replace($versionSource, $pattern, ('$0' + "`n        " + $updateEntries[$pattern]))
}
[IO.File]::WriteAllText($versionPath, $versionSource, [Text.UTF8Encoding]::new($false))

$rootViewPath = Join-Path $sourceRoot 'MFAAvalonia\Views\Windows\RootView.axaml.cs'
$rootView = [IO.File]::ReadAllText($rootViewPath)
$startAnnouncement = 'await Task.Delay\(300\);\s*await AnnouncementViewModel.CheckAnnouncement\(\);'
if ([regex]::Matches($rootView, $startAnnouncement).Count -ne 1) { throw '固定 MFA 启动公告入口不匹配。' }
$portableStartup = @'
await Task.Delay(300);
                    if (MaaPjskReleaseUpdate.IsPortable)
                    {
                        var shown = await Dispatcher.UIThread.InvokeAsync(MaaPjskReleaseUpdate.ShowUpdateResult);
                        VersionChecker.Check();
                        if (shown) return;
                    }
                    await AnnouncementViewModel.CheckAnnouncement();
'@
[IO.File]::WriteAllText($rootViewPath, [regex]::Replace($rootView, $startAnnouncement, $portableStartup), [Text.UTF8Encoding]::new($false))

$updateSettingsPath = Join-Path $modelTarget 'VersionUpdateSettingsUserControlModel.cs'
$updateSettings = [IO.File]::ReadAllText($updateSettingsPath)
$sourceList = 'public ObservableCollection<LocalizationViewModel> DownloadSourceList =>'
$sourceIndex = '_downloadSourceIndex = ConfigurationManager.Current.GetValue(ConfigurationKeys.DownloadSourceIndex, 1);'
if (-not $updateSettings.Contains($sourceList) -or -not $updateSettings.Contains($sourceIndex)) {
    throw '固定 MFA 更新来源设置入口不匹配。'
}
$updateSettings = $updateSettings.Replace($sourceList, $sourceList + ' MaaPjskReleaseUpdate.IsPortable ? [new() { Name = "GitHub" }] :')
$updateSettings = $updateSettings.Replace($sourceIndex, '_downloadSourceIndex = MaaPjskReleaseUpdate.IsPortable ? 0 : ConfigurationManager.Current.GetValue(ConfigurationKeys.DownloadSourceIndex, 1);')
[IO.File]::WriteAllText($updateSettingsPath, $updateSettings, [Text.UTF8Encoding]::new($false))

$processorPath = Join-Path $sourceRoot 'MFAAvalonia\Extensions\MaaFW\MaaProcessor.cs'
$processor = [IO.File]::ReadAllText($processorPath)
$statusPattern = 'if \(InstanceConfiguration.GetValue\(ConfigurationKeys.ContinueRunningWhenError, true\)\)\s*job.Wait\(\);\s*else\s*job.Wait\(\).ThrowIfNot\(MaaJobStatus.Succeeded\);'
if ([regex]::Matches($processor, $statusPattern).Count -ne 1) { throw '上游队列任务状态入口不匹配' }
$statusCheck = @'
var jobStatus = job.Wait();
            token.ThrowIfCancellationRequested();
            MaaPjskTaskStatus.Check(task, jobStatus,
                InstanceConfiguration.GetValue(ConfigurationKeys.ContinueRunningWhenError, true));
'@
[IO.File]::WriteAllText($processorPath, [regex]::Replace($processor, $statusPattern, $statusCheck), [Text.UTF8Encoding]::new($false))

$processor = [IO.File]::ReadAllText($processorPath)
$screenshotPattern = '(?s)    public async Task MeasureScreencapPerformanceAsync\(CancellationToken token\).*?(?=    async private Task HandleDeviceConnectionAsync)'
if ([regex]::Matches($processor, $screenshotPattern).Count -ne 1) { throw '上游截图预检入口不匹配' }
$screenshotPreflight = @'
    public async Task MeasureScreencapPerformanceAsync(CancellationToken token)
    {
        try
        {
            token.ThrowIfCancellationRequested();
            var controller = MaaTasker?.Controller
                ?? throw new InvalidOperationException("任务开始前截图预检失败：主任务控制器不存在。");
            var preflightElapsed = Stopwatch.StartNew();
            long validCaptureElapsed = 0;
            for (var sample = 0; sample < 2; sample++)
            {
                validCaptureElapsed += await MaaPjskScreenshotPreflight.CaptureAsync(() =>
                {
                    var job = controller.Screencap();
                    return () => job.Status;
                }, () =>
                {
                    using var image = new MaaImageBuffer();
                    return controller.GetCachedImage(image) && !image.IsEmpty && !image.IsInvalid
                        && image.Width > 0 && image.Height > 0 && image.Channels > 0;
                }, token, TimeSpan.FromSeconds(20) - preflightElapsed.Elapsed);
            }
            token.ThrowIfCancellationRequested();
            AddLog($"已取得两帧有效截图（共 {preflightElapsed.ElapsedMilliseconds} ms）。", (IBrush?)null);
            // 仅成功作业的提交至终态耗时参与性能提醒，排除恢复等待与图像读取。
            var average = validCaptureElapsed / 2;
            var warning = MaaPjskScreenshotPreflight.PerformanceWarning(average);
            if (warning > 0)
                AddLogByKey(warning == 2 ? LangKeys.ScreencapErrorTip : LangKeys.ScreencapWarningTip,
                    BrushHelper.ConvertToBrush("DarkGoldenrod"), false, false,
                    average.ToString(), ScreenshotType());
        }
        catch (OperationCanceledException) { throw; }
        catch (Exception error)
        {
            token.ThrowIfCancellationRequested();
            // 此处必须重新抛出，不能被通用任务包装吞掉后继续提交演出。
            DispatcherHelper.PostOnMainThread(() =>
            {
                AddLog(error.Message, BrushHelper.ConvertToBrush("DarkGoldenrod"));
                ToastHelper.Error("截图预检失败", error.Message);
            });
            throw;
        }
    }

'@
$processor = [regex]::Replace($processor, $screenshotPattern, $screenshotPreflight)
$connectionEntry = 'InitializeConnectionTasksAsync(token);'
if ($processor.Split(@($connectionEntry), [StringSplitOptions]::None).Count -ne 2) { throw '上游连接任务入队入口不匹配' }
# 关机属于本机任务。单独执行时，即使模拟器窗口消失也不能先启动窗口或等待 ADB 连接。
$coreEntry = 'AddCoreTasksAsync(taskAndParams, token);'
if ($processor.Split(@($coreEntry), [StringSplitOptions]::None).Count -ne 2) { throw '上游任务入队入口不匹配' }
$queueSetup = @'
var shutdownMuMu = MaaPjskMuMuQueue.Extract(taskAndParams);
            if (!shutdownMuMu || taskAndParams.Count > 0)
                InitializeConnectionTasksAsync(token, taskAndParams.Count > 0);
'@
$queueTail = @'
AddCoreTasksAsync(taskAndParams, token);
            if (shutdownMuMu)
                TaskQueue.Enqueue(MaaPjskMuMuQueue.Create(this, taskAndParams.Count == 0, token));
'@
$processor = $processor.Replace($connectionEntry, $queueSetup).Replace($coreEntry, $queueTail)
$connectionSignature = 'private void InitializeConnectionTasksAsync(CancellationToken token)'
if ($processor.Split(@($connectionSignature), [StringSplitOptions]::None).Count -ne 2) { throw '上游连接任务方法入口不匹配' }
$processor = $processor.Replace($connectionSignature, 'private void InitializeConnectionTasksAsync(CancellationToken token, bool validateScreenshot)')
$benchmarkEntry = 'TaskQueue.Enqueue(CreateMFATask(LangKeys.PerformanceBenchmark.ToLocalization(), async () =>'
if ($processor.Split(@($benchmarkEntry), [StringSplitOptions]::None).Count -ne 2) { throw '上游截图预检任务入队入口不匹配' }
$processor = $processor.Replace($benchmarkEntry, 'if (validateScreenshot) ' + $benchmarkEntry)
[IO.File]::WriteAllText($processorPath, $processor, [Text.UTF8Encoding]::new($false))
$executionPattern = 'async private Task ExecuteTasks\(CancellationToken token\)\s*\{'
if ([regex]::Matches($processor, $executionPattern).Count -ne 1) { throw '上游实际任务执行入口不匹配' }
$executionScope = @'
async private Task ExecuteTasks(CancellationToken token)
    {
        // 队列最后一项提前出队时仍在执行；作用域持续到实际任务返回和清理结束。
        using var sleepScope = TaskQueue.Count > 0 && !token.IsCancellationRequested
            ? await SystemSleepHelper.BeginTaskExecutionAsync(token) : null;
'@
[IO.File]::WriteAllText($processorPath, [regex]::Replace($processor, $executionPattern, $executionScope), [Text.UTF8Encoding]::new($false))

$performanceModelPath = Join-Path $modelTarget 'PerformanceUserControlModel.cs'
$performanceModel = [IO.File]::ReadAllText($performanceModelPath)
$preferenceRead = 'ConfigurationManager.Current.GetValue(ConfigurationKeys.PreventSleep, false)'
$preferenceWritePattern = 'partial void OnPreventSleepChanged\(bool value\) => HandlePropertyChanged\(ConfigurationKeys.PreventSleep, value, \(v\) =>\s*\{\s*SystemSleepHelper.ApplyPreventSleep\(v\);\s*\}\);'
if ($performanceModel.Split(@($preferenceRead), [StringSplitOptions]::None).Count -ne 2 -or
    [regex]::Matches($performanceModel, $preferenceWritePattern).Count -ne 1) { throw '上游防息屏开关入口不匹配' }
$performanceModel = $performanceModel.Replace($preferenceRead, 'SystemSleepHelper.GetPreventSleepSetting()')
$performanceModel = [regex]::Replace($performanceModel, $preferenceWritePattern, 'partial void OnPreventSleepChanged(bool value) => SystemSleepHelper.SavePreventSleepSetting(value);')
[IO.File]::WriteAllText($performanceModelPath, $performanceModel, [Text.UTF8Encoding]::new($false))

$appPath = Join-Path $sourceRoot 'MFAAvalonia\App.axaml.cs'
$appSource = [IO.File]::ReadAllText($appPath)
$startupMarker = 'desktop.MainWindow = window;'
if ([regex]::Matches($appSource, [regex]::Escape($startupMarker)).Count -ne 1) { throw '上游自动清理启动入口不匹配' }
$appSource = $appSource.Replace($startupMarker, $startupMarker + "`n                MaaPjskCacheMaintenance.Start();")
$shutdownPattern = 'private void OnShutdownRequested\(object sender, ShutdownRequestedEventArgs e\)\s*\{'
if ([regex]::Matches($appSource, $shutdownPattern).Count -ne 1) { throw '上游退出清理入口不匹配' }
$shutdown = @'
private void OnShutdownRequested(object sender, ShutdownRequestedEventArgs e)
    {
        MaaPjskCacheMaintenance.Shutdown();
        SystemSleepHelper.Shutdown();
        MaaPjskFirstLiveSync.Shutdown();
'@
[IO.File]::WriteAllText($appPath, [regex]::Replace($appSource, $shutdownPattern, $shutdown), [Text.UTF8Encoding]::new($false))

# 只修改当前开关的文本，保持原有配置键与关闭默认值。
$sleepLabels = @{
    'Strings.resx' = '任务运行中阻止息屏'
    'Strings.zh-Hant.resx' = '任務執行中阻止螢幕休眠'
    'Strings.en-US.resx' = 'Prevent display sleep while tasks run'
}
foreach ($file in $sleepLabels.Keys) {
    $languagePath = Join-Path $sourceRoot "MFAAvalonia\Assets\Localization\$file"
    $language = [IO.File]::ReadAllText($languagePath)
    $labelPattern = '(<data name="PreventSleep" xml:space="preserve">\s*<value>)[^<]*(</value>)'
    if ([regex]::Matches($language, $labelPattern).Count -ne 1) { throw "上游防息屏翻译入口不匹配：$file" }
    $language = [regex]::Replace($language, $labelPattern, ('${1}' + $sleepLabels[$file] + '${2}'))
    [IO.File]::WriteAllText($languagePath, $language, [Text.UTF8Encoding]::new($false))
}

$settingsPath = Join-Path $sourceRoot 'MFAAvalonia\Views\Pages\SettingsView.axaml'
$settings = [IO.File]::ReadAllText($settingsPath)
$marker = '<suki:SettingsLayout.Items>'
if (($settings.Split(@($marker), [StringSplitOptions]::None)).Count -ne 2) { throw '上游设置页入口不匹配' }
$entry = @'
<suki:SettingsLayout.Items>
                    <suki:SettingsLayoutItem Header="演奏设置">
                        <suki:SettingsLayoutItem.Content>
                            <settings:PerformanceSettingsUserControl />
                        </suki:SettingsLayoutItem.Content>
                    </suki:SettingsLayoutItem>
                    <suki:SettingsLayoutItem Header="谱面管理">
                        <suki:SettingsLayoutItem.Content>
                            <settings:ChartCatalogSettingsUserControl />
                        </suki:SettingsLayoutItem.Content>
                    </suki:SettingsLayoutItem>
'@
[IO.File]::WriteAllText($settingsPath, $settings.Replace($marker, $entry), [Text.UTF8Encoding]::new($false))

$taskPath = Join-Path $sourceRoot 'MFAAvalonia\ViewModels\Pages\TaskQueueViewModel.cs'
$taskSource = [IO.File]::ReadAllText($taskPath)
$deviceGuard = 'var skipDeviceCheck = beforeTask.Contains('
if ($taskSource.Split(@($deviceGuard), [StringSplitOptions]::None).Count -ne 2) { throw '上游任务设备检查入口不匹配' }
$standaloneGuard = @'
// 窗口已关闭时设备列表可能为空。仅单独关机交给电脑端核对记住的连接，混合队列保留原检查。
        var shutdownOnly = CurrentController == MaaControllerTypes.Adb &&
            MFAAvalonia.Extensions.MaaFW.MaaPjskMuMuQueue.OnlyShutdown(TaskItemViewModels
                .Where(t => !t.IsResourceOptionItem && (t.IsChecked || t.IsCheckedWithNull == null))
                .Select(t => t.InterfaceItem?.Entry));
        var skipDeviceCheck = shutdownOnly || beforeTask.Contains(
'@
$taskSource = $taskSource.Replace($deviceGuard, $standaloneGuard)
$pattern = 'public void StartTask\(\)\s*\{'
if ([regex]::Matches($taskSource, $pattern).Count -ne 1) { throw '上游任务启动入口不匹配' }
$guard = @'
public void StartTask()
    {
        using var startGate = MaaPjskMaintenance.EnterTaskStart();
        // 维护期间所有实例都暂停新任务启动，避免下载和演出同时进行。
        if (MaaPjskMaintenance.IsBusy || MaaPjskReleaseUpdate.IsBusy)
        {
            ToastHelper.Warn("资源维护中", "请等待谱面同步或发行更新结束后，再开始演出任务。");
            return;
        }
        if (!MFAAvalonia.ViewModels.UsersControls.Settings.PerformanceSettingsUserControlModel.FlushBeforeTaskStart())
        {
            ToastHelper.Warn("演奏设置未保存", "请检查演奏设置中的数值或保存错误，保存成功后再启动任务。");
            return;
        }
        MaaPjskDiagnostics.ApplyFramework();
'@
[IO.File]::WriteAllText($taskPath, [regex]::Replace($taskSource, $pattern, $guard), [Text.UTF8Encoding]::new($false))

& (Join-Path $PSScriptRoot 'patch-mfa-diagnostics.ps1') -SourceRoot $sourceRoot -ProjectRoot $projectRoot
& (Join-Path $PSScriptRoot 'patch-mfa-device-guard.ps1') -SourceRoot $sourceRoot -ProjectRoot $projectRoot

# 暂停任务期间的主动内存回收；.NET 自行触发的 GC 仍由运行时管理。
$memoryPath = Join-Path $sourceRoot 'MFAAvalonia\Helper\AvaloniaMemoryCracker.cs'
$memorySource = [IO.File]::ReadAllText($memoryPath)
$memoryShouldCleanup = 'var shouldCleanup = ShouldPerformCleanup(currentMemory, memoryInfo);'
$memoryExecute = 'var result = ExecuteGcOnDedicatedThread(request);'
foreach ($contract in @($memoryShouldCleanup, $memoryExecute)) {
    if ($memorySource.Split(@($contract), [StringSplitOptions]::None).Count -ne 2) {
        throw "上游主动内存清理入口不匹配：$contract"
    }
}
$memorySource = $memorySource.Replace($memoryShouldCleanup, 'var shouldCleanup = !MaaPjskMaintenance.HasExecuting && !MaaPjskMaintenance.IsBusy && ShouldPerformCleanup(currentMemory, memoryInfo);')
$memorySource = $memorySource.Replace($memoryExecute, @'
var result = default(GcResult);
                    MaaPjskMaintenance.TryRunIdleMemoryCleanup(() => result = ExecuteGcOnDedicatedThread(request));
'@)
[IO.File]::WriteAllText($memoryPath, $memorySource, [Text.UTF8Encoding]::new($false))

# 真实队列和停止回调都必须连到同一作用域桥，不能只编译出一个未被调用的弹窗工具。
$patchedProcessor = [IO.File]::ReadAllText($processorPath)
foreach ($contract in @(
    'if (MaaPjskFailureSummary.ModeFor(task) is not null)',
    'failureSummary.Prepare(task, param)',
    'HandleStopResult(status, stopResult, onlyStart, action, isUpdateRelated, failureSummary)',
    'private void ExecuteStopCore(bool finished, Func<Task> stopAction, MaaPjskFailureSummary? failureSummary)',
    'await stopAction();',
    'failureSummary?.MarkTaskSubmitted();',
    'executionSummary?.MarkExecutionReturned();',
    'EnqueueCommand(() => StopProjectExecution(status, finished, onlyStart, action, summary))'
)) {
    if ($patchedProcessor.Split(@($contract), [StringSplitOptions]::None).Count -ne 2) {
        throw "失败重试终态桥未接入实际 MFA 路径：$contract"
    }
}
if ($patchedProcessor.Contains('Action stopAction') -or $patchedProcessor.Contains('var stopResult = MaaJobStatus.Succeeded;') -or
    $patchedProcessor.Contains('EnqueueCommand(() => StopInternal(status, finished, onlyStart, action))') -or
    ([regex]::Matches($patchedProcessor, 'catch \(Exception ex\) \{ HandleStopException\(ex, failureSummary\); \}').Count -ne 2)) {
    throw '失败重试停止桥仍有未等待的旧签名、假定成功或缺失异常捕获。'
}

$desktopProject = Join-Path $sourceRoot 'MFAAvalonia.Desktop\MFAAvalonia.Desktop.csproj'
if (-not $ReleasePackage) {
    $buildRoot = Join-Path $outputRoot 'build'
    $compiled = Join-Path $staging 'build'
    dotnet build $desktopProject -c Release -r win-x64 --artifacts-path $staging -o $compiled --nologo -v quiet
    if ($LASTEXITCODE -ne 0) { throw '谱面管理设置页编译失败' }
    New-Item -ItemType Directory -Force -Path $buildRoot | Out-Null
    Copy-Item -LiteralPath (Join-Path $compiled 'MFAAvalonia.exe') -Destination $buildRoot -Force
    Copy-Item -LiteralPath (Join-Path $compiled 'MFAAvalonia.Core.dll') -Destination $outputRoot -Force
    @{
        source_ref = 'v2.12.0'
        device_guard_core_sha256 = (Get-FileHash -LiteralPath (Join-Path $outputRoot 'MFAAvalonia.Core.dll') -Algorithm SHA256).Hash
        icon_sha256 = (Get-FileHash -LiteralPath $projectIcon -Algorithm SHA256).Hash
        host_sha256 = (Get-FileHash -LiteralPath (Join-Path $buildRoot 'MFAAvalonia.exe') -Algorithm SHA256).Hash
        stock_host_sha256 = (Get-FileHash -LiteralPath (Join-Path $RuntimeSource 'MFAAvalonia.exe') -Algorithm SHA256).Hash
        stock_sha256 = (Get-FileHash -LiteralPath $stockLibrary -Algorithm SHA256).Hash
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $outputRoot 'compatibility.json') -Encoding UTF8
    Write-Host '谱面管理设置页已生成，下次部署 MaaPJSK 时自动应用。'
} else {
    if (-not $PublishOutput) { $PublishOutput = Join-Path $projectRoot '.local\release-v0.9.4\mfa-self-contained' }

    $desktop = [IO.File]::ReadAllText($desktopProject)
    $branding = @'
    <PropertyGroup Condition="'$(MaaPjskPackageBuild)' == 'true'">
        <AssemblyName>MaaPJSK</AssemblyName>
        <OutputName>MaaPJSK</OutputName>
    </PropertyGroup>
'@
    [IO.File]::WriteAllText($desktopProject, $desktop.Replace('</Project>', $branding + "`n</Project>"), [Text.UTF8Encoding]::new($false))
    dotnet publish $desktopProject -c Release -r win-x64 --self-contained true -p:MaaPjskPackageBuild=true -o $PublishOutput --nologo -v quiet
    if ($LASTEXITCODE -ne 0) { throw 'MaaPJSK 自包含发行主程序构建失败。' }
    New-Item -ItemType Directory -Force -Path (Join-Path $PublishOutput 'packaging') | Out-Null
    @{
        schema = 1
        mfa_ref = 'v2.12.0'
        mfa_commit = (git -C $MfaSource rev-parse v2.12.0).Trim()
        overlay_sha256 = (Get-FileHash -LiteralPath (Join-Path $projectRoot 'mfa-chart-ui\MaaPjskReleaseUpdate.cs') -Algorithm SHA256).Hash.ToLowerInvariant()
        download_sha256 = (Get-FileHash -LiteralPath (Join-Path $projectRoot 'mfa-chart-ui\MaaPjskReleaseDownload.cs') -Algorithm SHA256).Hash.ToLowerInvariant()
        core_sha256 = (Get-FileHash -LiteralPath (Join-Path $PublishOutput 'libs\MFAAvalonia.Core.dll') -Algorithm SHA256).Hash.ToLowerInvariant()
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $PublishOutput 'packaging\overlay-build.json') -Encoding UTF8
}
} finally {
    $stage = Get-Item -LiteralPath $staging -Force
    if ($stage.Parent.FullName -ne $outputRoot -or ($stage.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw '拒绝清理项目设置页目录之外的构建产物'
    }
    Remove-Item -LiteralPath $stage.FullName -Recurse -Force
}
