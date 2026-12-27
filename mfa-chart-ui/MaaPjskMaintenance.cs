using MFAAvalonia.Extensions.MaaFW;
using MFAAvalonia.ViewModels.Windows;
using MFAAvalonia.ViewModels.Other;
using System;
using System.Linq;
using System.Threading;

namespace MFAAvalonia.Helper;

public static class MaaPjskMaintenance
{
    public static readonly object Sync = new();
    private static bool _maintenance;
    private static int _executing;
    private static long _idleVersion;

    // 只在 UI 线程检查实例和队列。开始任务或保存设置后，旧扫描即使跨过短任务也不能继续删除。
    public static long? CaptureIdleVersion()
    {
        lock (Sync) return CanBegin() ? _idleVersion : null;
    }

    public static void WhileIdle(long version, Action action)
    {
        lock (Sync)
        {
            if (_maintenance || _executing != 0 || version != _idleVersion)
                throw new OperationCanceledException();
            action();
        }
    }
    public static bool HasExecuting { get { lock (Sync) return _executing != 0; } }
    public static bool IsBusy { get { lock (Sync) return _maintenance; } }
    public static IDisposable EnterTaskStart()
    {
        Monitor.Enter(Sync);
        _idleVersion++;
        return new Scope(() => Monitor.Exit(Sync));
    }
    private static bool CanBegin() =>
        !_maintenance && _executing == 0
        && !(Instances.IsResolved<RootViewModel>() && Instances.RootViewModel.IsRunning)
        && !(Instances.IsResolved<InstanceTabBarViewModel>() && Instances.InstanceTabBarViewModel.Tabs.Any(tab => tab.IsRunning))
        && !MaaProcessor.Processors.Any(p => p.TaskQueue.Count > 0 || p.IsConnecting
            || p.MaaTasker?.IsRunning == true || p.MaaTasker?.IsStopping == true);

    public static bool TryBegin()
    {
        lock (Sync)
        {
            if (!CanBegin()) return false;
            _idleVersion++;
            _maintenance = true;
            return true;
        }
    }
    public static void End() { lock (Sync) _maintenance = false; }
    public static bool TryBeginPreparation(MaaProcessor? owner)
    {
        lock (Sync)
        {
            // 唯一启动租约仍持有时才允许前置同步；其他实例不能共享取消源或跨过维护。
            if (_maintenance || _executing != 1 || MaaProcessor.Processors.Any(p =>
                (p != owner && p.TaskQueue.Count > 0) || p.IsConnecting
                || p.MaaTasker?.IsRunning == true || p.MaaTasker?.IsStopping == true)) return false;
            _maintenance = true;
            return true;
        }
    }
    public static IDisposable BeginExecution()
    {
        lock (Sync)
        {
            if (_maintenance) throw new InvalidOperationException("维护正在进行，不能开始任务。");
            _idleVersion++;
            _executing++;
        }
        return new Scope(() => { lock (Sync) _executing--; });
    }

    public static bool TryRunIdleMemoryCleanup(Action cleanup)
    {
        // 在 GC 工作线程上复核，并与任务执行租约互斥；已入队的清理也不能跨进新任务。
        lock (Sync)
        {
            if (_executing != 0 || _maintenance) return false;
            cleanup();
            return true;
        }
    }
    private sealed class Scope(Action release) : IDisposable
    {
        private Action? _release = release;
        public void Dispose() => Interlocked.Exchange(ref _release, null)?.Invoke();
    }
}
