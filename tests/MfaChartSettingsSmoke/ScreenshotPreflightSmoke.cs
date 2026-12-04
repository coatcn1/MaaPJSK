using MaaFramework.Binding;
using MFAAvalonia.Extensions.MaaFW;
using MFAAvalonia.Helper.ValueType;
using MFAAvalonia.Helper;
using Avalonia;
using Avalonia.Headless;
using System.Reflection;
using System.Runtime.CompilerServices;

internal static partial class Program
{
    private static int ScreenshotPreflightProbe()
    {
        async Task Check()
        {
            int requests = 0, reads = 0;
            Func<MaaJobStatus> Start(MaaJobStatus result)
            {
                requests++;
                return () => result;
            }
            Task Capture(Func<Func<MaaJobStatus>> start, Func<bool> read, CancellationToken token = default,
                TimeSpan? timeout = null) => MaaPjskScreenshotPreflight.CaptureAsync(start, read, token,
                    timeout ?? TimeSpan.FromSeconds(2), TimeSpan.Zero);
            await Capture(() => Start(MaaJobStatus.Succeeded), () => { reads++; return true; });
            Require(requests == 1 && reads == 1, "正常截图须即时通过并读取一次图像");
            requests = reads = 0;
            await Capture(() => Start(requests < 2 ? MaaJobStatus.Failed : MaaJobStatus.Succeeded),
                () => { reads++; return true; });
            Require(requests == 3 && reads == 1, "瞬态失败须重试，失败作业不能读取旧缓存");
            requests = reads = 0;
            await Capture(() => Start(MaaJobStatus.Succeeded), () => ++reads >= 3);
            Require(requests == 3 && reads == 3, "成功状态空图须重新截图而不是计作有效采样");
            requests = reads = 0;
            var failed = new MFATask { Action = () => Capture(() => Start(MaaJobStatus.Failed),
                () => { reads++; return true; }) };
            Require(await failed.Run(default) == MFATask.MFATaskStatus.FAILED && requests == 21 && reads == 0,
                "持续失败须经真实MFATask.Run返回FAILED且不读缓存");
            requests = reads = 0;
            var pending = new MFATask { Action = () => Capture(() => Start(MaaJobStatus.Running),
                () => { reads++; return true; }, timeout: TimeSpan.FromMilliseconds(1)) };
            Require(await pending.Run(default) == MFATask.MFATaskStatus.FAILED && requests == 1 && reads == 0,
                "未完成作业超时不得再发请求或读图");
            using var canceled = new CancellationTokenSource();
            requests = 0;
            var stopped = new MFATask { Action = () => Capture(() =>
            {
                requests++;
                canceled.Cancel();
                return () => MaaJobStatus.Running;
            }, () => throw new Exception("取消后不得读缓存"), canceled.Token) };
            Require(await stopped.Run(canceled.Token) == MFATask.MFATaskStatus.STOPPED && requests == 1,
                "取消须经真实MFATask.Run返回STOPPED且不追加截图");
            var readError = new MFATask { Action = () => Capture(() => Start(MaaJobStatus.Succeeded),
                () => throw new InvalidOperationException("图像解码失败")) };
            Require(await readError.Run(default) == MFATask.MFATaskStatus.FAILED,
                "图像读取异常不得被任务包装吞掉");
            foreach (var duration in new[] { 0, 450, 850 })
            {
                var measured = await MaaPjskScreenshotPreflight.CaptureAsync(() =>
                {
                    Thread.Sleep(duration);
                    return () => MaaJobStatus.Succeeded;
                }, () => true, default);
                Require(MaaPjskScreenshotPreflight.PerformanceWarning(measured) ==
                    (duration == 0 ? 0 : duration == 450 ? 1 : 2),
                    "成功作业须保留快速、400ms与800ms性能提醒门槛");
            }
            requests = 0;
            var recovered = await MaaPjskScreenshotPreflight.CaptureAsync(() =>
            {
                requests++;
                return () => requests == 1 ? MaaJobStatus.Failed : MaaJobStatus.Succeeded;
            }, () => { Thread.Sleep(450); return true; }, default,
                TimeSpan.FromSeconds(3), TimeSpan.FromMilliseconds(450));
            Require(requests == 2 && MaaPjskScreenshotPreflight.PerformanceWarning(recovered) == 0,
                "失败后的重试等待与图像校验耗时不能触发慢截图告警");
        }
        Check().GetAwaiter().GetResult();
        AppBuilder.Configure<SmokeApplication>().UseHeadless(new AvaloniaHeadlessPlatformOptions()).SetupWithoutStarting();
        var processor = (MaaProcessor)RuntimeHelpers.GetUninitializedObject(typeof(MaaProcessor));
        typeof(MaaProcessor).GetField("<InstanceId>k__BackingField", BindingFlags.NonPublic | BindingFlags.Instance)!
            .SetValue(processor, "screenshot-preflight-offscreen");
        var queue = new ObservableQueue<MFATask>();
        typeof(MaaProcessor).GetField("<TaskQueue>k__BackingField", BindingFlags.NonPublic | BindingFlags.Instance)!
            .SetValue(processor, queue);
        var executions = 0;
        queue.Enqueue(new MFATask { Action = () => MaaPjskScreenshotPreflight.CaptureAsync(
            () => () => MaaJobStatus.Failed, () => throw new Exception("失败不读缓存"), default,
            TimeSpan.FromSeconds(2), TimeSpan.Zero) });
        queue.Enqueue(new MFATask { Action = () => { executions++; return Task.CompletedTask; } });
        var execute = typeof(MaaProcessor).GetMethod("ExecuteTasks", BindingFlags.NonPublic | BindingFlags.Instance)!;
        Wait(Task.Run(async () => await (Task)execute.Invoke(processor, [CancellationToken.None])!));
        Require(executions == 0 && queue.Count == 1,
            "真实ExecuteTasks遇截图预检失败必须保留后续任务且不执行");
        var status = typeof(MaaProcessor).GetField("Status", BindingFlags.NonPublic | BindingFlags.Instance)!;
        Require((MFATask.MFATaskStatus)status.GetValue(processor)! == MFATask.MFATaskStatus.FAILED,
            "真实ExecuteTasks必须保留截图失败终态");
        var initialize = typeof(MaaProcessor).GetMethod("InitializeConnectionTasksAsync", BindingFlags.NonPublic | BindingFlags.Instance)!;
        queue.Clear();
        initialize.Invoke(processor, [CancellationToken.None, false]);
        Require(queue.Count == 2, "空业务队列须保留启动脚本和连接，仅跳过截图预检");
        queue.Clear();
        initialize.Invoke(processor, [CancellationToken.None, true]);
        Require(queue.Count == 3, "业务队列须沿真实入口追加公共截图预检");
        Console.WriteLine($"Screenshot preflight: {_checks} checks passed (no controller/device).");
        return 0;
    }
}
