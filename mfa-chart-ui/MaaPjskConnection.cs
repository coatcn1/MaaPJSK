using System;
using MFAAvalonia.Helper;
using MFAAvalonia.Helper.ValueType;

namespace MFAAvalonia.Extensions.MaaFW;

internal static class MaaPjskConnection
{
    // 同一控制器可能由启动探测、用户重连或已有队列复用，均在发出请求之前检查。
    internal static bool CanUseDevice(this MaaProcessor processor, bool required = false)
    {
        if ((processor.ViewModel?.CurrentController ?? MaaControllerTypes.Adb) != MaaControllerTypes.Adb)
            return true;
        var device = processor.Config.AdbDevice;
        var reason = MaaPjskDeviceGuard.Conflict(device.AdbSerial, device.Config);
        if (reason == null) return true;
        LoggerHelper.Warning(reason);
        DispatcherHelper.PostOnMainThread(() =>
        {
            processor.ViewModel?.SetConnected(false);
            processor.AddLog(reason, "DarkGoldenrod");
        });
        if (required) throw new InvalidOperationException(reason);
        return false;
    }
}
