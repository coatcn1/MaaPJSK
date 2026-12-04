using MaaFramework.Binding;
using System;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;

namespace MFAAvalonia.Extensions.MaaFW;

public static class MaaPjskScreenshotPreflight
{
    public static int PerformanceWarning(long milliseconds) => milliseconds >= 800 ? 2 : milliseconds >= 400 ? 1 : 0;

    public static async Task<long> CaptureAsync(Func<Func<MaaJobStatus>> start,
        Func<bool> readFreshImage, CancellationToken token, TimeSpan? totalTimeout = null,
        TimeSpan? retryDelay = null)
    {
        var timeout = totalTimeout ?? TimeSpan.FromSeconds(20);
        var delay = retryDelay ?? TimeSpan.FromSeconds(1);
        var elapsed = Stopwatch.StartNew();
        string reason = "未取得可读图像";
        token.ThrowIfCancellationRequested();
        if (timeout <= TimeSpan.Zero)
            throw new InvalidOperationException("任务开始前截图预检超时：本次预检预算已耗尽。");
        for (var attempt = 1; attempt <= 21; attempt++)
        {
            token.ThrowIfCancellationRequested();
            if (attempt > 1 && elapsed.Elapsed >= timeout)
                break;
            var sampleElapsed = Stopwatch.StartNew();
            // 每次只保留一个作业；取消或超时后绝不再提交请求或读取缓存。
            var status = start();
            MaaJobStatus result;
            while (true)
            {
                token.ThrowIfCancellationRequested();
                result = status();
                if (result != MaaJobStatus.Pending && result != MaaJobStatus.Running)
                    break;
                if (elapsed.Elapsed >= timeout)
                    throw new InvalidOperationException("任务开始前截图预检超时：当前截图作业尚未完成，已停止启动任务；未追加截图请求。");
                await Task.Delay(10, token);
            }
            sampleElapsed.Stop();
            token.ThrowIfCancellationRequested();
            if (result == MaaJobStatus.Succeeded && readFreshImage())
            {
                token.ThrowIfCancellationRequested();
                return sampleElapsed.ElapsedMilliseconds;
            }
            reason = result == MaaJobStatus.Succeeded ? "截图作业成功但没有可读图像" : $"截图作业状态为 {result}";
            var remaining = timeout - elapsed.Elapsed;
            if (remaining <= TimeSpan.Zero)
                break;
            if (attempt < 21)
                await Task.Delay(remaining < delay ? remaining : delay, token);
        }
        throw new InvalidOperationException($"任务开始前截图预检失败：{reason}（重试预算已耗尽）。任务尚未提交，请重新连接 MuMu，或关闭本项目 MFA 后用原启动入口重新打开。");
    }
}
