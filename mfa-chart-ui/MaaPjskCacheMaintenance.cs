using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Avalonia.Threading;
using Newtonsoft.Json.Linq;

namespace MFAAvalonia.Helper;

public static class MaaPjskCacheMaintenance
{
    public sealed record Result(int Files, long Bytes, IReadOnlyList<string> Errors);
    private static readonly DispatcherTimer Timer = new() { Interval = TimeSpan.FromSeconds(30) };
    private static readonly CancellationTokenSource ShutdownToken = new();
    private static bool _started;

    public static void Start()
    {
        if (_started) return;
        _started = true;
        Timer.Tick += CheckWhenIdle;
        Timer.Start();
    }

    public static void Shutdown()
    {
        Timer.Stop();
        ShutdownToken.Cancel();
    }

    private static async void CheckWhenIdle(object? sender, EventArgs args)
    {
        Timer.Stop();
        var interval = TimeSpan.FromMinutes(1);
        try
        {
            if (MaaPjskMaintenance.CaptureIdleVersion() is not long version) return;
            var result = await Task.Run(() => ClearExpired(AppContext.BaseDirectory, DateTime.UtcNow,
                version, ShutdownToken.Token));
            if (result is null) return;
            interval = result.Errors.Count == 0 ? TimeSpan.FromDays(1) : TimeSpan.FromMinutes(15);
            if (result.Files > 0 || result.Errors.Count > 0)
                LoggerHelper.Info($"自动清理已删除 {result.Files} 个过期文件，释放 {result.Bytes / 1048576.0:F2} MiB，跳过 {result.Errors.Count} 项。");
        }
        catch (OperationCanceledException) { }
        catch (Exception error)
        {
            interval = TimeSpan.FromMinutes(15);
            LoggerHelper.Warning($"自动清理暂缓：{error.Message}");
        }
        finally
        {
            if (!ShutdownToken.IsCancellationRequested)
            {
                Timer.Interval = interval;
                Timer.Start();
            }
        }
    }

    public static Result? ClearExpired(string root, DateTime utcNow, long version, CancellationToken token)
    {
        // 开关缺省时启用。配置缺失、损坏或指向其他目录时不猜测用户的清理意愿。
        var config = Path.Combine(root, "config", "performance-settings.json");
        RejectLinkedAncestors(config);
        var settings = JObject.Parse(File.ReadAllText(config));
        var enabled = settings["auto_clean_logs"];
        if (settings["schema_version"]?.Type != JTokenType.Integer || settings.Value<int?>("schema_version") != 1 ||
            (enabled != null && (enabled.Type != JTokenType.Boolean || !enabled.Value<bool>()))) return null;
        return Clean(root, utcNow.AddDays(-7), version, token);
    }

    private static void RejectLinkedAncestors(string path)
    {
        for (string? current = Path.GetFullPath(path); current != null; current = Path.GetDirectoryName(current))
            if ((File.GetAttributes(current) & FileAttributes.ReparsePoint) != 0)
                throw new IOException($"拒绝清理链接路径：{Path.GetFileName(current)}");
    }

    public static Result Clear(string root) => Clean(root, null, 0, CancellationToken.None);

    private static Result Clean(string root, DateTime? cutoff, long version, CancellationToken token)
    {
        root = Path.GetFullPath(root).TrimEnd(Path.DirectorySeparatorChar);
        var errors = new List<string>();
        int files = 0;
        long bytes = 0;
        void Mutate(string path, Action action)
        {
            if (cutoff is null) { action(); return; }
            // 遍历和统计在后台完成，仅对单次删除与任务启动互斥。
            RejectLinkedAncestors(path);
            MaaPjskMaintenance.WhileIdle(version, () =>
            {
                token.ThrowIfCancellationRequested();
                action();
            });
        }

        bool Safe(string path)
        {
            var full = Path.GetFullPath(path);
            if (!full.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)
                || (File.GetAttributes(full) & FileAttributes.ReparsePoint) != 0)
            {
                errors.Add($"已拒绝不安全路径：{Path.GetFileName(path)}");
                return false;
            }
            return true;
        }
        void Visit(string path, int depth = 0)
        {
            try
            {
                token.ThrowIfCancellationRequested();
                if (depth > 64) throw new IOException("诊断目录嵌套过深");
                if (!Safe(path)) return;
                if (Directory.Exists(path))
                {
                    var previous = files;
                    foreach (var entry in Directory.EnumerateFileSystemEntries(path)) Visit(entry, depth + 1);
                    if ((cutoff is null || (depth > 0 && files > previous))
                        && !Directory.EnumerateFileSystemEntries(path).Any())
                        Mutate(path, () => Directory.Delete(path));
                }
                else if (!string.Equals(Path.GetFileName(path), "results.csv", StringComparison.OrdinalIgnoreCase))
                {
                    var file = new FileInfo(path);
                    if (cutoff is not null && (!IsDiagnostic(file) || file.LastWriteTimeUtc >= cutoff.Value)) return;
                    Mutate(path, () =>
                    {
                        file.Refresh();
                        if (!file.Exists || (file.Attributes & FileAttributes.ReparsePoint) != 0 ||
                            (cutoff is not null && file.LastWriteTimeUtc >= cutoff.Value)) return;
                        long length = file.Length;
                        file.Delete();
                        files++;
                        bytes += length;
                    });
                }
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception error)
            {
                if (errors.Count < 50) errors.Add($"{Path.GetFileName(path)}：{error.Message}");
            }
        }
        // 只遍历项目诊断目录；配置、校准、谱面及运行环境不在清理范围。
        if ((File.GetAttributes(root) & FileAttributes.ReparsePoint) != 0)
            return new(0, 0, new[] { "根目录是重解析点，已拒绝清理。" });
        foreach (var name in new[] { "debug", "logs", "screencap" })
        {
            var path = Path.Combine(root, name);
            if (Directory.Exists(path)) Visit(path);
        }
        var config = Path.Combine(root, "config");
        if (Directory.Exists(config) && Safe(config))
            foreach (var path in Directory.EnumerateFiles(config, "failure-*.png", SearchOption.TopDirectoryOnly)) Visit(path);
        return new(files, bytes, errors);
    }

    // 自动清理只处理已知诊断格式，保留所有 CSV 和其他未知文件。
    private static bool IsDiagnostic(FileInfo file) =>
        file.Extension.ToLowerInvariant() is ".log" or ".json" or ".jsonl" or ".jlog" or ".html"
            or ".png" or ".jpg" or ".jpeg" or ".webp" or ".bmp"
        || (file.Name.StartsWith("maafw.log.", StringComparison.OrdinalIgnoreCase)
            && (file.Extension.Equals(".bak", StringComparison.OrdinalIgnoreCase)
                || uint.TryParse(file.Extension.AsSpan(1), out _)));
}
