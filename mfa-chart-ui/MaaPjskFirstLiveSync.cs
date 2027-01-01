using MFAAvalonia.ViewModels.UsersControls.Settings;
using MFAAvalonia.Extensions.MaaFW;
using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using Avalonia.Threading;

namespace MFAAvalonia.Helper;

public static class MaaPjskFirstLiveSync
{
    private static readonly CancellationTokenSource ShutdownCancellation = new();
    private static bool _completed;
    public static CancellationToken ShutdownToken => ShutdownCancellation.Token;
    public static bool IsPrepared { get { lock (MaaPjskMaintenance.Sync) return _completed; } }
    public static ChartCatalogSettingsUserControlModel Model { get; } = new();
    public static bool NeedsSync(IEnumerable<string?> entries)
    {
        lock (MaaPjskMaintenance.Sync)
            return !_completed && System.Linq.Enumerable.Any(entries, IsChartEntry);
    }
    // 游戏内 AUTO 仍须检查任务结果，但不使用本地谱面，也不消耗首次同步机会。
    public static bool IsLiveEntry(string? entry) => entry is "AutoLive" || IsChartEntry(entry);
    private static bool IsChartEntry(string? entry) => entry is "SoloChartLive" or "ChallengeChartLive"
        or "CooperativeChartLive" or "FiveVsFiveChartLive" or "OneShotChartLive" or "SoloChartCalibration";
    public static async Task PrepareAsync(CancellationToken token, MaaProcessor? owner = null)
    {
        // 子进程两条输出与绑定属性沿同一 UI 上下文推进，避免并发改写进度队列。
        var synchronization = await Dispatcher.UIThread.InvokeAsync(() => Model.RunAutomaticSyncAsync(token, owner));
        token.ThrowIfCancellationRequested();
        ShutdownToken.ThrowIfCancellationRequested();
        if (synchronization == ChartSyncOutcome.UseLocalOnce)
        {
            // 仅让已经排队的本轮任务继续，不缓存为进程内同步成功。
            owner?.AddLog("已跳过本次谱面更新，继续使用本地谱面。下次启动任务时会重新更新。");
            return;
        }
        if (synchronization != ChartSyncOutcome.Updated)
            throw new InvalidOperationException($"演出未启动。{Model.StatusText}");
        lock (MaaPjskMaintenance.Sync) _completed = true;
    }
    public static void Shutdown()
    {
        ShutdownCancellation.Cancel();
        Model.ShutdownProcess();
    }
}
