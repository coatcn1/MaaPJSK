using MFAAvalonia.Helper;

internal static partial class Program
{
    private static void CheckRetention(string root, string outside)
    {
        var now = new DateTime(2026, 12, 27, 0, 0, 0, DateTimeKind.Utc);
        var settings = Path.Combine(root, "config", "performance-settings.json");
        string Write(string name, int days)
        {
            var path = Path.Combine(root, name);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            File.WriteAllText(path, "fixture");
            File.SetLastWriteTimeUtc(path, now.AddDays(-days));
            return path;
        }

        var expired = new[] {
            Write("debug/solo-chart-runs/old/summary.json", 8),
            Write("debug/solo-chart-runs/old/trace.jsonl", 9),
            Write("debug/solo-chart-runs/mixed/screen.webp", 10),
            Write("logs/log-old.log", 8), Write("debug/maafw.log.bak", 9), Write("screencap/fail.png", 8),
            Write("config/failure-expired.png", 8)
        };
        var kept = new[] {
            Write("debug/solo-chart-runs/mixed/new.json", 6), Write("logs/boundary.log", 7),
            Write("debug/solo-chart-runs/results.csv", 20), Write("debug/notes.txt", 10), Write("debug/maafw.log.csv", 12),
            Write("config/calibration-profiles/expert.json", 15), Write("resource/charts/chart.json", 10),
            Write(Path.Combine(outside, "protected.log"), 8)
        };
        var version = MaaPjskMaintenance.CaptureIdleVersion() ?? throw new Exception("空闲时应可开始扫描");
        MaaPjskCacheMaintenance.Result? Run(long captured) =>
            MaaPjskCacheMaintenance.ClearExpired(root, now, captured, CancellationToken.None);
        foreach (var value in new[] { "false", "null", "1", "\"true\"" })
        {
            File.WriteAllText(settings, "{\"schema_version\":1,\"auto_clean_logs\":" + value + "}");
            Require(Run(version) == null && expired.All(File.Exists), "关闭或无效开关时不删除");
        }
        File.WriteAllText(settings, "{\"schema_version\":1}");
        using (MaaPjskMaintenance.BeginExecution())
            Require(MaaPjskMaintenance.CaptureIdleVersion() == null, "执行期间不可开始自动清理");
        try { Run(version); throw new Exception("旧扫描未被任务取消"); }
        catch (OperationCanceledException) { }
        Require(expired.All(File.Exists), "新任务启动后旧扫描不得继续删除");
        version = MaaPjskMaintenance.CaptureIdleVersion()!.Value;
        Require(MaaPjskMaintenance.TryBegin(), "应能取得设置维护租约");
        try
        {
            Require(MaaPjskMaintenance.CaptureIdleVersion() == null, "维护期间不可启动扫描");
            try { Run(version); throw new Exception("维护期间仍在清理"); }
            catch (OperationCanceledException) { }
        }
        finally { MaaPjskMaintenance.End(); }
        version = MaaPjskMaintenance.CaptureIdleVersion()!.Value;
        try
        {
            MaaPjskCacheMaintenance.ClearExpired(root, now, version, new CancellationToken(true));
            throw new Exception("关闭应用时仍在清理");
        }
        catch (OperationCanceledException) { }
        Require(expired.All(File.Exists), "维护或关机取消不得继续删除");
        var locked = Write("logs/locked.log", 8);
        MaaPjskCacheMaintenance.Result? result;
        using (File.Open(locked, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
        {
            result = Run(version);
            Require(result?.Errors.Any(message => message.Contains("locked.log")) == true && File.Exists(locked),
                "占用文件保留待下次重试，其他文件继续处理");
        }
        Require(result?.Files == expired.Length && result.Errors.Count > 0 && !expired.Any(File.Exists)
            && kept.All(File.Exists), "七天边界、混合目录、CSV、配置、谱面和链接路径必须安全");
        Require(!Directory.Exists(Path.GetDirectoryName(expired[0])), "删除过期文件后清理空的子目录");
        Require(Run(version)?.Files == 1 && !File.Exists(locked), "释放后重试须清除之前被占用的旧日志");
        Require(Run(MaaPjskMaintenance.CaptureIdleVersion()!.Value)?.Files == 0, "连续执行不得重复计数");
    }
}
