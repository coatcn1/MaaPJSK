param([string]$SourceRoot, [string]$ProjectRoot)
$ErrorActionPreference = 'Stop'
$core = Join-Path $SourceRoot 'MFAAvalonia'
$extension = Join-Path $core 'Extensions\MaaFW'
$processor = Join-Path $extension 'MaaProcessor.cs'
$view = Join-Path $core 'ViewModels\Pages\TaskQueueViewModel.cs'
$window = Join-Path $core 'Views\Windows\RootView.axaml.cs'
foreach ($name in @('MaaPjskDeviceGuard.cs','MaaPjskConnection.cs')) {
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "mfa-chart-ui\$name") -Destination $extension -Force
}

function Set-PjskGuardHook([string]$Path, [string]$Needle, [string]$Replacement) {
    $source = [IO.File]::ReadAllText($Path)
    if ($source.Split(@($Needle), [StringSplitOptions]::None).Count -ne 2) {
        throw "上游设备连接入口不匹配：$Needle"
    }
    [IO.File]::WriteAllText($Path, $source.Replace($Needle, $Replacement), [Text.UTF8Encoding]::new($false))
}

# 共存时只还原保存的选择，禁止启动和重连自动扫描后改用列表首项。仍可手动刷新和选择其他模拟器。
Set-PjskGuardHook $view 'var shouldKeepMatchingSavedDeviceStrictly = strictLaunchTarget' @'
if (CurrentController == MaaControllerTypes.Adb && MaaPjskDeviceGuard.HasPeer)
        {
            allowAutoDetect = false;
            strictLaunchTarget = false;
        }
        var shouldKeepMatchingSavedDeviceStrictly = strictLaunchTarget
'@
Set-PjskGuardHook $window 'if (!Convert.ToBoolean(GlobalConfiguration.GetValue(ConfigurationKeys.NoAutoStart, bool.FalseString))' @'
var pjskShared = vm.CurrentController == MaaControllerTypes.Adb && MaaPjskDeviceGuard.HasPeer;
                        if (pjskShared)
                            vm.TryReadAdbDeviceFromConfig(inTask: false, allowAutoDetect: false);
                        if (pjskShared && !vm.Processor.CanUseDevice())
                        {
                            // 保留可操作的窗口，跳过启动脚本、设备发现及连接探测。
                        }
                        else if (!Convert.ToBoolean(GlobalConfiguration.GetValue(ConfigurationKeys.NoAutoStart, bool.FalseString))
'@
Set-PjskGuardHook $view 'if (!MFAAvalonia.ViewModels.UsersControls.Settings.PerformanceSettingsUserControlModel.FlushBeforeTaskStart())' @'
if (!Processor.CanUseDevice()) return;
        if (!MFAAvalonia.ViewModels.UsersControls.Settings.PerformanceSettingsUserControlModel.FlushBeforeTaskStart())
'@
Set-PjskGuardHook $processor 'await GetTaskerAsync();' @'
if (!this.CanUseDevice()) return;
            await GetTaskerAsync();
'@
Set-PjskGuardHook $processor 'if (ViewModel?.IsConnected == true && MaaTasker?.Controller?.IsConnected == true)' @'
this.CanUseDevice(required: true);
            if (ViewModel?.IsConnected == true && MaaTasker?.Controller?.IsConnected == true)
'@
Set-PjskGuardHook $processor 'await EnsureAdbTargetReadyAsync(token, showMessage, delayFingerprintMatching);' @'
if (!MaaPjskDeviceGuard.HasPeer)
                    await EnsureAdbTargetReadyAsync(token, showMessage, delayFingerprintMatching);
'@
Set-PjskGuardHook $processor 'var job = maa.AppendTask(task, param ?? "{}");' @'
this.CanUseDevice(required: true);
        var job = maa.AppendTask(task, param ?? "{}");
'@
# 主控制器和截图控制器共用最终入口。核对与构造使用同一次读取的参数，避免切换设备时沿用旧判断。
Set-PjskGuardHook $processor 'return new MaaAdbController(' @'
var target = Config.AdbDevice;
                var serial = target.AdbSerial;
                var config = target.Config;
                if (MaaPjskDeviceGuard.Conflict(serial, config) is string conflict)
                    throw new InvalidOperationException(conflict);
                return new MaaAdbController(
'@
Set-PjskGuardHook $processor '                    Config.AdbDevice.AdbSerial,' '                    serial,'
Set-PjskGuardHook $processor '!string.IsNullOrWhiteSpace(Config.AdbDevice.Config) ? Config.AdbDevice.Config : "{}"' '!string.IsNullOrWhiteSpace(config) ? config : "{}"'

# ADB 服务由所有模拟器共享。共存期间不可执行 kill-server、强制重启或自动拉起默认实例。
Set-PjskGuardHook $processor 'var retrySteps = new List<Func<CancellationToken, Task<bool>>>' @'
if (MaaPjskDeviceGuard.HasPeer)
        {
            this.CanUseDevice(required: true);
            return await RetryConnectionAsync(token, showMessage, ReconnectByAdb, LangKeys.TryToReconnect);
        }
        var retrySteps = new List<Func<CancellationToken, Task<bool>>>
'@
foreach ($call in @('await ProcessHelper.RestartAdbAsync(Config.AdbDevice.AdbPath);','ProcessHelper.HardRestartAdb(Config.AdbDevice.AdbPath);')) {
    Set-PjskGuardHook $processor $call ('if (MaaPjskDeviceGuard.HasPeer) throw new InvalidOperationException("其他 MFA 运行中，不重启共享 ADB 服务。");' + [Environment]::NewLine + '        ' + $call)
}
Set-PjskGuardHook $processor 'await ProcessHelper.ReconnectByAdbAsync(Config.AdbDevice.AdbPath, Config.AdbDevice.AdbSerial);' @'
this.CanUseDevice(required: true);
        await ProcessHelper.ReconnectByAdbAsync(Config.AdbDevice.AdbPath, Config.AdbDevice.AdbSerial);
'@
