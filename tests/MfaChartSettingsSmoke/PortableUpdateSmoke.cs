using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Threading;
using Avalonia.VisualTree;
using MFAAvalonia.Helper;
using SukiUI.Controls;
using System.Net;
using System.Net.Http.Headers;
using System.Reflection;

internal static partial class Program
{
    private sealed class UpdateHttpHandler(Func<HttpRequestMessage, HttpResponseMessage> respond) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            var response = respond(request);
            response.RequestMessage ??= request;
            return Task.FromResult(response);
        }
    }

    private static void CheckPortableUpdate(string screenshotDirectory)
    {
        var updater = typeof(MaaPjskReleaseUpdate);
        var downloader = updater.Assembly.GetType("MFAAvalonia.Helper.MaaPjskReleaseDownload")!;
        var getLatest = downloader.GetMethod("GetLatestAsync", BindingFlags.Static | BindingFlags.NonPublic)!;
        var download = downloader.GetMethod("DownloadAsync", BindingFlags.Static | BindingFlags.NonPublic)!;
        const string github = "https://github.com/coatcn1/MaaPJSK/releases/";
        const string asset = github + "download/v0.9.4/MaaPJSK-v0.9.4-win-x64-update.zip";
        using var discovery = new HttpClient(new UpdateHttpHandler(request =>
        {
            if (request.RequestUri!.Host == "api.github.com")
                return new HttpResponseMessage(HttpStatusCode.Forbidden);
            if (request.RequestUri.AbsoluteUri == github + "latest")
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    RequestMessage = new HttpRequestMessage(HttpMethod.Get, github + "tag/v0.9.4"),
                };
            Require(request.RequestUri.AbsoluteUri == github + "expanded_assets/v0.9.4"
                && request.Headers.Authorization == null, "REST 限流后只查询同项目的公开资产，不转发 API 凭据");
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent($"<a href=\"{asset}\">ZIP</a><a href=\"{asset}.sha256\">SHA256</a>"),
            };
        }));
        var releaseTask = (Task)getLatest.Invoke(null, [discovery, "fixture-token"])!;
        Wait(releaseTask);
        var selected = releaseTask.GetType().GetProperty("Result")!.GetValue(releaseTask)!;
        Require((string)selected.GetType().GetProperty("ArchiveUrl")!.GetValue(selected)! == asset,
            "便携更新必须选择稳定标签的项目更新包");

        var directory = Directory.CreateTempSubdirectory("maapjsk-updater-smoke-");
        var target = Path.Combine(directory.FullName, "update.zip");
        byte[] data = [1, 2, 3, 4, 5, 6, 7, 8];
        var requests = 0;
        try
        {
            using var transfer = new HttpClient(new UpdateHttpHandler(request =>
            {
                if (++requests == 1)
                {
                    Require(request.Headers.Range == null, "首个下载请求从头开始");
                    return new HttpResponseMessage(HttpStatusCode.OK)
                    {
                        Content = new ByteArrayContent(data[..2]) { Headers = { ContentLength = data.Length } },
                    };
                }
                Require(request.Headers.Range?.ToString() == "bytes=2-", "正文中断后从已经写入的字节续传");
                return new HttpResponseMessage(HttpStatusCode.PartialContent)
                {
                    Content = new ByteArrayContent(data[2..]) { Headers = { ContentRange = new ContentRangeHeaderValue(2, 7, 8) } },
                };
            }));
            Wait((Task)download.Invoke(null, [transfer, asset, target, null])!);
            Require(requests == 2 && File.ReadAllBytes(target).SequenceEqual(data) && !File.Exists(target + ".part"),
                "续传完成后按字节保留完整响应，移除分片文件");
        }
        finally
        {
            directory.Delete(recursive: true);
        }

        var host = new SukiToastHost { Manager = Instances.ToastManager };
        var window = new Window { Width = 650, Height = 240, Content = host };
        window.Show();
        var toastType = updater.GetNestedType("ProgressToast", BindingFlags.NonPublic)!;
        var toast = Activator.CreateInstance(toastType)!;
        try
        {
            var progressType = downloader.GetNestedType("Progress", BindingFlags.NonPublic)!;
            var progress = Activator.CreateInstance(progressType, 2L * 1024 * 1024, 4L * 1024 * 1024, 1024L * 1024)!;
            Wait((Task)toastType.GetMethod("ReportAsync")!.Invoke(toast, [progress])!);
            var bar = (ProgressBar)toastType.GetField("_bar", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(toast)!;
            Require(bar.Value == 50 && bar.ShowProgressText && !bar.IsIndeterminate, "原生进度条按有效字节显示精确进度");
            var size = (TextBlock)toastType.GetField("_size", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(toast)!;
            var speed = (TextBlock)toastType.GetField("_speed", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(toast)!;
            Require(size.Text?.Contains('/') == true && !string.IsNullOrWhiteSpace(speed.Text), "显示已下载和总大小及实际速度");
            Dispatcher.UIThread.RunJobs();
            Require(host.GetVisualDescendants().Contains(bar), "进度条已挂在界面实际使用的原生 Toast");
            using var frame = window.CaptureRenderedFrame();
            Require(frame != null, "更新进度提示可离屏渲染");
            frame!.Save(Path.Combine(screenshotDirectory, "portable-update-progress.png"));
        }
        finally
        {
            toastType.GetMethod("Close")!.Invoke(toast, null);
            window.Close();
        }
    }
}
