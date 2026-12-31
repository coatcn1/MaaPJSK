#nullable enable
using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using MaaFramework.Binding;
using MFAAvalonia.Configuration;
using MFAAvalonia.Helper;
using MFAAvalonia.Helper.Converters;
using MFAAvalonia.Helper.ValueType;

namespace MFAAvalonia.Extensions.MaaFW;

public static class MaaPjskMuMuQueue
{
    public static bool OnlyShutdown(IEnumerable<string?> entries)
    {
        bool selected = false;
        foreach (var entry in entries)
        {
            if (entry != "MuMuShutdown") return false;
            selected = true;
        }
        return selected;
    }

    // 仅整理本轮已勾选的任务，不改变界面顺序。重复勾选也只会在游戏任务全部成功后执行一次。
    public static bool Extract(List<MaaProcessor.NodeAndParam> tasks) =>
        tasks.RemoveAll(task => task.Entry == "MuMuShutdown") > 0;

    private static MaaPjskMuMuShutdown? Target(MaaProcessor processor, bool standalone)
    {
        if (processor.ViewModel?.CurrentController != MaaControllerTypes.Adb) return null;
        var device = processor.Config.AdbDevice;
        if (!string.IsNullOrWhiteSpace(device.AdbSerial))
            return new(device.AdbPath, device.AdbSerial, device.Config);
        // 窗口已关时自动检测可能清空当前设备。仅单独关机可使用当前 MFA 实例记住的连接。
        if (standalone && processor.InstanceConfiguration.GetValue(ConfigurationKeys.RememberAdb, true)
            && processor.InstanceConfiguration.TryGetValue(ConfigurationKeys.AdbDevice, out AdbDeviceInfo saved,
                new UniversalEnumConverter<AdbInputMethods>(), new UniversalEnumConverter<AdbScreencapMethods>()))
            return new(saved.AdbPath, saved.AdbSerial, saved.Config);
        return null;
    }

    internal static MFATask Create(MaaProcessor processor, bool standalone, CancellationToken token)
    {
        var snapshot = Target(processor, standalone);
        void Log(string message)
        {
            LoggerHelper.Info($"[MuMuShutdown] {message}");
            processor.AddLog(message);
        }
        return new MFATask
        {
            Name = "关闭 MuMu 模拟器",
            Type = MFATask.MFATaskType.MFA,
            OwnerViewModel = processor.ViewModel,
            Action = () =>
            {
                token.ThrowIfCancellationRequested();
                try
                {
                    if (snapshot is null || snapshot != Target(processor, standalone))
                        throw new InvalidOperationException("未找到已选的 MuMu 连接或连接已改变");
                    if (MaaPjskDeviceGuard.Conflict(snapshot.Serial, snapshot.Config) is string conflict)
                        throw new InvalidOperationException(conflict);
                    if (!snapshot.Stop(token.ThrowIfCancellationRequested, Log))
                        throw new InvalidOperationException("未能确认后台虚拟机退出");
                    return Task.CompletedTask;
                }
                catch (OperationCanceledException) { throw; }
                catch (Exception ex)
                {
                    Log($"MuMu 关机未确认，{ex.Message}。未强制结束进程。");
                    throw;
                }
            }
        };
    }
}
