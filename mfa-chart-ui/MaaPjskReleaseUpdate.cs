using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Threading;
using MFAAvalonia.Configuration;
using MFAAvalonia.Extensions;
using MFAAvalonia.Extensions.MaaFW;
using MFAAvalonia.Helper.ValueType;
using MFAAvalonia.ViewModels.Pages;
using MFAAvalonia.ViewModels.Windows;
using MFAAvalonia.Views.Windows;
using Newtonsoft.Json.Linq;
using SukiUI.Controls;
using SukiUI.Enums;
using SukiUI.Toasts;
using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;

namespace MFAAvalonia.Helper;

public static class MaaPjskReleaseUpdate
{
    private const string PendingPlanKey = "MaaPjskPendingUpdatePlan";
    private const string BusyMessage = "请结束演出或谱面维护，并等待任务清理完成后再更新。";
    private const int Checking = 1;
    private const int Updating = 2;
    private static int _busy;
    private static string Root => AppContext.BaseDirectory;
    private static string ManifestPath => Path.Combine(Root, "package-manifest.json");
    public static bool IsBusy => Volatile.Read(ref _busy) == Updating;
    public static bool IsPortable => File.Exists(ManifestPath);

    // 队列最后一项已经出队时，实际任务和清理仍可能在执行。
    public static IDisposable BeginExecution() => MaaPjskMaintenance.BeginExecution();

    public static bool IsIdle => !MaaPjskMaintenance.HasExecuting
        && !Instances.RootViewModel.IsRunning
        && !MaaProcessor.Processors.Any(p => p.TaskQueue.Count > 0 || p.IsConnecting
            || p.MaaTasker?.IsRunning == true || p.MaaTasker?.IsStopping == true);

    private static Version InstalledVersion()
    {
        var manifest = JObject.Parse(File.ReadAllText(ManifestPath));
        if (manifest.Value<string>("package") != "MaaPJSK" || manifest.Value<string>("architecture") != "win-x64")
            throw new InvalidDataException("发行包身份无效，请使用 MaaPJSK 完整包。");
        return MaaPjskReleaseDownload.ParseVersion(manifest.Value<string>("version"));
    }

    private static HttpClient CreateClient()
    {
        var client = VersionChecker.CreateHttpClientWithProxy();
        client.DefaultRequestHeaders.UserAgent.ParseAdd("MaaPJSK-release-updater");
        return client;
    }

    private static async Task<JObject> PrepareAsync(string archive, Version? expectedVersion, Func<Task> onExtract)
    {
        var start = new ProcessStartInfo(Path.Combine(Root, "runtime", "python", "python.exe"))
        {
            WorkingDirectory = Root,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = System.Text.Encoding.UTF8,
            StandardErrorEncoding = System.Text.Encoding.UTF8
        };
        foreach (var argument in new[] { "-X", "utf8", Path.Combine(Root, "scripts", "update-release.py"),
            "prepare", "--root", Root, "--archive", archive, "--sidecar", archive + ".sha256", "--progress" })
            start.ArgumentList.Add(argument);
        if (expectedVersion != null)
        {
            start.ArgumentList.Add("--expected-version");
            start.ArgumentList.Add(expectedVersion.ToString());
        }

        using var process = Process.Start(start) ?? throw new IOException("无法启动更新包校验。");
        var error = process.StandardError.ReadToEndAsync();
        JObject? result = null;
        while (await process.StandardOutput.ReadLineAsync().ConfigureAwait(false) is { } line)
        {
            var message = JObject.Parse(line);
            if (message.Value<string>("stage") == "extract")
                await onExtract().ConfigureAwait(false);
            else
                result = message;
        }
        await process.WaitForExitAsync().ConfigureAwait(false);
        if (process.ExitCode != 0)
        {
            var details = (await error.ConfigureAwait(false)).Trim();
            LoggerHelper.Error($"更新包准备进程退出（{process.ExitCode}）：{details}");
            var message = details.Split('\n').Last().Trim();
            throw new InvalidDataException(string.IsNullOrEmpty(message) ? $"更新包准备进程退出（{process.ExitCode}）。" : message);
        }
        return result ?? throw new InvalidDataException("更新包校验未返回计划。");
    }

    public static async Task CheckAsync()
    {
        if (Interlocked.CompareExchange(ref _busy, Checking, 0) != 0)
            return;

        try
        {
            await Dispatcher.UIThread.InvokeAsync(() => Instances.RootViewModel.SetUpdating(true));
            var installed = InstalledVersion();
            using var client = CreateClient();
            var release = await MaaPjskReleaseDownload.GetLatestAsync(client, Instances.VersionUpdateSettingsUserControlModel.GitHubToken)
                .ConfigureAwait(false);
            LoggerHelper.Info($"MaaPJSK 发行检查完成：已安装 v{installed}，GitHub v{release.Version}。");
            await Dispatcher.UIThread.InvokeAsync(() =>
            {
                if (release.Version > installed)
                    ShowAvailable(release.Version);
                else
                    ShowCurrent(installed);
            });
        }
        catch (Exception error)
        {
            LoggerHelper.Error("检查 MaaPJSK 发行更新失败。", error);
            ToastHelper.Error("MaaPJSK 更新检查失败", error.Message, -1);
        }
        finally
        {
            await Dispatcher.UIThread.InvokeAsync(() => Instances.RootViewModel.SetUpdating(false));
            Interlocked.Exchange(ref _busy, 0);
        }
    }

    private static void ShowAvailable(Version version)
    {
        var window = Instances.RootViewModel;
        var tag = $"v{version}";
        window.WindowUpdateInfo = LangKeys.MirrorChyanResourceUpdateShortTip.ToLocalizationFormatted(false, tag);
        window.TempResourceUpdateAction = ShowPrompt;
        ShowPrompt();

        void ShowPrompt() => Instances.ToastManager.CreateToast()
            .WithTitle(LangKeys.UpdateResource.ToLocalization())
            .WithContent("MaaPJSK" + LangKeys.NewVersionAvailableLatestVersion.ToLocalization() + tag)
            .Dismiss().After(TimeSpan.FromSeconds(6))
            .WithActionButton(LangKeys.Later.ToLocalization(), _ => { }, true, SukiButtonStyles.Basic)
            .WithActionButton(LangKeys.Update.ToLocalization(), _ => VersionChecker.UpdateResourceAsync(), true)
            .Queue();
    }

    private static void ShowCurrent(Version installed)
    {
        Instances.RootViewModel.WindowUpdateInfo = string.Empty;
        Instances.RootViewModel.TempResourceUpdateAction = null;
        ToastHelper.Info(LangKeys.ResourcesAreLatestVersion.ToLocalization(), $"MaaPJSK v{installed}");
    }

    public static async Task UpdateAsync(string? localPackagePath = null, Action? onCurrent = null)
    {
        if (Interlocked.CompareExchange(ref _busy, Updating, 0) != 0)
        {
            ToastHelper.Warn(LangKeys.Warning.ToLocalization(), LangKeys.CurrentOtherUpdatingTask.ToLocalization());
            return;
        }

        var leased = false;
        var handedOff = false;
        var upToDate = false;
        ProgressToast? toast = null;
        DirectoryInfo? downloadDirectory = null;
        var phase = "准备更新";
        try
        {
            leased = await Dispatcher.UIThread.InvokeAsync(MaaPjskMaintenance.TryBegin);
            if (!leased)
            {
                ToastHelper.Warn(LangKeys.Warning.ToLocalization(), BusyMessage);
                return;
            }

            toast = await Dispatcher.UIThread.InvokeAsync(() =>
            {
                Instances.RootViewModel.SetUpdating(true);
                return new ProgressToast();
            });
            var installed = InstalledVersion();
            LoggerHelper.Info($"MaaPJSK 开始发行更新：已安装 v{installed}，本地包={localPackagePath != null}。");
            Version? expectedVersion = null;
            string archive;
            if (string.IsNullOrWhiteSpace(localPackagePath))
            {
                phase = LangKeys.GettingLatestResources.ToLocalization();
                using var client = CreateClient();
                var release = await MaaPjskReleaseDownload.GetLatestAsync(client, Instances.VersionUpdateSettingsUserControlModel.GitHubToken)
                    .ConfigureAwait(false);
                if (release.Version <= installed)
                {
                    upToDate = true;
                    LoggerHelper.Info($"MaaPJSK 已是最新版本 v{installed}，跳过下载。");
                    await Dispatcher.UIThread.InvokeAsync(() => ShowCurrent(installed));
                    return;
                }

                expectedVersion = release.Version;
                downloadDirectory = Directory.CreateTempSubdirectory("maapjsk-download-");
                archive = Path.Combine(downloadDirectory.FullName, release.Name);
                phase = LangKeys.Downloading.ToLocalization();
                await toast.SetStatusAsync(phase);
                LoggerHelper.Info($"MaaPJSK 开始下载发行更新：v{release.Version}，文件={release.Name}。");
                await MaaPjskReleaseDownload.DownloadAsync(client, release.ArchiveUrl, archive, toast.ReportAsync)
                    .ConfigureAwait(false);
                phase = "下载 SHA256 校验文件";
                await toast.SetStatusAsync(phase);
                await MaaPjskReleaseDownload.DownloadAsync(client, release.ChecksumUrl, archive + ".sha256")
                    .ConfigureAwait(false);
            }
            else
            {
                archive = Path.GetFullPath(localPackagePath);
            }

            phase = LangKeys.Verifying.ToLocalization();
            await toast.SetStatusAsync(phase);
            LoggerHelper.Info($"MaaPJSK 开始校验发行包：{Path.GetFileName(archive)}。");
            var prepared = await PrepareAsync(archive, expectedVersion, async () =>
            {
                phase = LangKeys.Extracting.ToLocalization();
                LoggerHelper.Info("发行 ZIP 的 SHA256 校验通过，开始解压及校验受控文件。");
                await toast.SetStatusAsync(phase);
            }).ConfigureAwait(false);
            var plan = prepared.Value<string>("plan") ?? throw new InvalidDataException("更新计划缺失。");

            phase = LangKeys.ApplyingUpdate.ToLocalization();
            await toast.SetStatusAsync(phase);
            // 已取得维护租约，交接前仍核对实际任务和连接状态，确保正常退出。
            await Dispatcher.UIThread.InvokeAsync(() =>
            {
                if (!IsIdle) throw new InvalidOperationException(BusyMessage);
                GlobalConfiguration.SetValue(PendingPlanKey, plan);
                try
                {
                    StartApplyHelper(plan);
                }
                catch
                {
                    GlobalConfiguration.SetValue(PendingPlanKey, string.Empty);
                    throw;
                }
                handedOff = true;
                LoggerHelper.Info($"发行更新包校验完毕，正常退出后应用。更新计划：{plan}");
                toast.Close();
                Instances.ShutdownApplication();
            });
        }
        catch (Exception error)
        {
            LoggerHelper.Error($"MaaPJSK 更新失败（{phase}）。", error);
            ToastHelper.Error($"MaaPJSK 更新失败（{phase}）", error.Message, -1);
        }
        finally
        {
            if (downloadDirectory != null)
            {
                try { downloadDirectory.Delete(recursive: true); }
                catch (Exception error) when (error is IOException or UnauthorizedAccessException)
                {
                    LoggerHelper.Warning($"清理本次发行下载文件失败：{error.Message}");
                }
            }

            if (!handedOff)
            {
                await Dispatcher.UIThread.InvokeAsync(() =>
                {
                    toast?.Close();
                    if (leased) Instances.RootViewModel.SetUpdating(false);
                });
                if (leased) MaaPjskMaintenance.End();
                Interlocked.Exchange(ref _busy, 0);
                if (upToDate && onCurrent != null)
                    await Dispatcher.UIThread.InvokeAsync(onCurrent);
            }
        }
    }

    private static void StartApplyHelper(string plan)
    {
        var directory = Path.GetDirectoryName(plan)!;
        var start = new ProcessStartInfo("powershell.exe")
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            WorkingDirectory = directory
        };
        foreach (var argument in new[] { "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
            Path.Combine(directory, "apply-release-update.ps1"), "-Plan", plan,
            "-ParentId", Environment.ProcessId.ToString() }) start.ArgumentList.Add(argument);
        using var process = Process.Start(start) ?? throw new IOException("无法启动退出后的更新助手。");
    }

    internal static bool ShowUpdateResult()
    {
        var plan = GlobalConfiguration.GetValue(PendingPlanKey);
        if (string.IsNullOrEmpty(plan)) return false;
        try
        {
            var record = JObject.Parse(File.ReadAllText(plan));
            var version = MaaPjskReleaseDownload.ParseVersion(record["manifest"]?.Value<string>("version"));
            var errorPath = Path.Combine(Path.GetDirectoryName(plan)!, "update-error.txt");
            if (File.Exists(errorPath))
            {
                var error = File.ReadAllText(errorPath).Trim();
                LoggerHelper.Error($"发行更新助手报告失败：{error}");
                ToastHelper.Error("MaaPJSK 更新助手失败", error, -1);
                return false;
            }
            var installed = InstalledVersion();
            if (version != installed)
            {
                ToastHelper.Warn("MaaPJSK 更新未完成", $"当前仍在使用 v{installed}。");
                return false;
            }

            // 发布说明取已安装包中经过 SHA256 校验的文档，失败回退时不会展示新版本。
            var notesPath = Path.Combine(Root, "docs", $"release-notes-v{version}.md");
            if (!File.Exists(notesPath))
            {
                ToastHelper.Info("MaaPJSK 更新完成", $"已安装 v{version}。");
                return false;
            }
            new ChangelogView
            {
                DataContext = new ChangelogViewModel
                {
                    Type = AnnouncementType.Release,
                    AnnouncementInfo = File.ReadAllText(notesPath)
                }
            }.Show();
            return true;
        }
        catch (Exception error)
        {
            LoggerHelper.Warning($"读取发行更新结果失败：{error.Message}");
            return false;
        }
        finally
        {
            GlobalConfiguration.SetValue(PendingPlanKey, string.Empty);
        }
    }

    internal sealed class ProgressToast
    {
        private readonly TaskQueueViewModel? _queue = Instances.InstanceTabBarViewModel.ActiveTab?.TaskQueueViewModel;
        private readonly ISukiToast _toast;
        private readonly ProgressBar _bar = new() { Height = 10, Margin = new Thickness(0, 5), ShowProgressText = true, IsIndeterminate = true };
        private readonly TextBlock _size = new() { Text = LangKeys.GettingLatestResources.ToLocalization() };
        private readonly TextBlock _speed = new() { HorizontalAlignment = HorizontalAlignment.Right };

        public ProgressToast()
        {
            var details = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto"), Children = { _size, _speed } };
            Grid.SetColumn(_speed, 1);
            var panel = new StackPanel { Children = { _bar, details } };
            _toast = Instances.ToastManager.CreateToast()
                .WithTitle(LangKeys.UpdateResource.ToLocalization()).WithContent(panel).Queue();
        }

        public async Task SetStatusAsync(string status) => await Dispatcher.UIThread.InvokeAsync(() =>
        {
            _bar.IsIndeterminate = true;
            _size.Text = status;
            _speed.Text = string.Empty;
        });

        public async Task ReportAsync(MaaPjskReleaseDownload.Progress value) => await Dispatcher.UIThread.InvokeAsync(() =>
        {
            _bar.IsIndeterminate = value.Total is not > 0;
            _bar.Value = value.Total is > 0 ? Math.Clamp(100d * value.Bytes / value.Total.Value, 0, 100) : 0;
            var downloaded = MaaProcessor.FormatFileSize(value.Bytes);
            _size.Text = value.Total is long total ? $"{downloaded}/{MaaProcessor.FormatFileSize(total)}" : downloaded;
            _speed.Text = MaaProcessor.FormatDownloadSpeed(value.BytesPerSecond);
            if (value.Total is > 0)
                _queue?.OutputDownloadProgress(value.Bytes, value.Total.Value, (int)Math.Min(value.BytesPerSecond, int.MaxValue));
        });

        public void Close()
        {
            if (_toast is SukiToast toast) toast.Dismiss();
            else Instances.ToastManager.Dismiss(_toast);
            _queue?.ClearDownloadProgress();
        }
    }
}
