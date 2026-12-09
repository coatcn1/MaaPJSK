using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;

namespace MFAAvalonia.Helper;

internal static class MaaPjskReleaseDownload
{
    private const string Repository = "coatcn1/MaaPJSK";
    private const string Releases = "https://github.com/" + Repository + "/releases/";
    private const int Attempts = 3;

    internal sealed record Release(Version Version, string Name, string ArchiveUrl)
    {
        public string ChecksumUrl => ArchiveUrl + ".sha256";
    }

    internal readonly record struct Progress(long Bytes, long? Total, long BytesPerSecond);

    internal static Version ParseVersion(string? version)
    {
        if (version is null || !Regex.IsMatch(version, @"\A[0-9]+\.[0-9]+\.[0-9]+\z")
            || !Version.TryParse(version, out var parsed))
            throw new InvalidDataException("没有有效的稳定发行版本号。");
        return parsed;
    }

    internal static async Task<Release> GetLatestAsync(HttpClient client, string? githubToken)
    {
        string tag;
        string[] urls;
        try
        {
            using var request = new HttpRequestMessage(HttpMethod.Get, $"https://api.github.com/repos/{Repository}/releases/latest");
            request.Headers.Accept.ParseAdd("application/vnd.github+json");
            if (!string.IsNullOrWhiteSpace(githubToken))
                request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", githubToken);
            using var response = await client.SendAsync(request).ConfigureAwait(false);
            response.EnsureSuccessStatusCode();
            var document = JObject.Parse(await response.Content.ReadAsStringAsync().ConfigureAwait(false));
            tag = document.Value<string>("tag_name") ?? "";
            urls = document["assets"]?.OfType<JObject>()
                .Select(asset => asset.Value<string>("browser_download_url") ?? "").ToArray() ?? [];
        }
        catch (Exception error) when (error is HttpRequestException or JsonException or OperationCanceledException)
        {
            LoggerHelper.Warning($"GitHub REST 更新检查失败，改用稳定版发布页：{error.Message}");
            using var latest = await client.GetAsync(Releases + "latest", HttpCompletionOption.ResponseHeadersRead)
                .ConfigureAwait(false);
            latest.EnsureSuccessStatusCode();
            var releasePage = latest.RequestMessage?.RequestUri?.AbsoluteUri ?? "";
            var tagPrefix = Releases + "tag/";
            if (!releasePage.StartsWith(tagPrefix, StringComparison.Ordinal))
                throw new InvalidDataException("GitHub 发布页未返回本项目的稳定标签。");
            tag = releasePage[tagPrefix.Length..];
            _ = ParseTag(tag);
            var html = await client.GetStringAsync(Releases + "expanded_assets/" + tag).ConfigureAwait(false);
            urls = Regex.Matches(html, "href=\"([^\"]+)\"")
                .Select(link => WebUtility.HtmlDecode(link.Groups[1].Value))
                .Select(url => url.StartsWith('/') ? "https://github.com" + url : url)
                .ToArray();
        }

        var version = ParseTag(tag);
        var name = $"MaaPJSK-{tag}-win-x64-update.zip";
        var archiveUrl = Releases + "download/" + tag + "/" + name;
        if (!urls.Contains(archiveUrl, StringComparer.Ordinal) || !urls.Contains(archiveUrl + ".sha256", StringComparer.Ordinal))
            throw new InvalidDataException($"{tag} 缺少本项目的 Windows x64 更新包或 SHA256 文件。");
        return new Release(version, name, archiveUrl);
    }

    private static Version ParseTag(string tag) =>
        ParseVersion(tag.StartsWith('v') ? tag[1..] : null);

    internal static async Task DownloadAsync(HttpClient client, string url, string target,
        Func<Progress, Task>? report = null)
    {
        for (var attempt = 1; ; attempt++)
        {
            try
            {
                await TransferAsync(client, url, target, report).ConfigureAwait(false);
                return;
            }
            catch (Exception error) when (attempt < Attempts && (error is HttpRequestException or IOException or OperationCanceledException))
            {
                LoggerHelper.Warning($"下载更新包中断，准备续传（{attempt}/{Attempts}）：{error.Message}");
                await Task.Delay(TimeSpan.FromSeconds(attempt)).ConfigureAwait(false);
            }
        }
    }

    private static async Task TransferAsync(HttpClient client, string url, string target, Func<Progress, Task>? report)
    {
        var partial = target + ".part";
        var offset = File.Exists(partial) ? new FileInfo(partial).Length : 0;
        using var request = new HttpRequestMessage(HttpMethod.Get, url);
        if (offset > 0)
            request.Headers.Range = new RangeHeaderValue(offset, null);
        using var response = await client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead).ConfigureAwait(false);
        var range = response.Content.Headers.ContentRange;
        if (response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable && offset > 0)
        {
            if (range?.Length == offset)
            {
                File.Move(partial, target);
                if (report != null) await report(new Progress(offset, offset, 0)).ConfigureAwait(false);
                return;
            }
            File.Delete(partial);
        }
        response.EnsureSuccessStatusCode();

        var append = response.StatusCode == HttpStatusCode.PartialContent;
        if (append && (range?.Unit != "bytes" || range.From != offset || range.Length is not long length
            || range.To != length - 1 || length <= offset))
        {
            File.Delete(partial);
            throw new IOException("下载服务器返回的续传范围不匹配。");
        }
        // 服务器忽略 Range 时，完整响应从头写入，避免把它拼接到旧分片。
        if (!append) offset = 0;

        var total = append ? range!.Length : response.Content.Headers.ContentLength;
        var timer = Stopwatch.StartNew();
        var received = offset;
        var lastReport = TimeSpan.Zero;
        using var stall = new CancellationTokenSource();
        await using (var input = await response.Content.ReadAsStreamAsync().ConfigureAwait(false))
        await using (var output = new FileStream(partial, append ? FileMode.Append : FileMode.Create,
            FileAccess.Write, FileShare.None, bufferSize: 64 * 1024, useAsync: true))
        {
            if (report != null) await report(new Progress(received, total, 0)).ConfigureAwait(false);
            var buffer = new byte[64 * 1024];
            while (true)
            {
                // 响应头的超时不覆盖正文，连接长时间无字节时让下一次请求续传。
                stall.CancelAfter(TimeSpan.FromSeconds(60));
                var count = await input.ReadAsync(buffer.AsMemory(), stall.Token).ConfigureAwait(false);
                stall.CancelAfter(Timeout.InfiniteTimeSpan);
                if (count == 0) break;
                await output.WriteAsync(buffer.AsMemory(0, count)).ConfigureAwait(false);
                received += count;
                if (report != null && timer.Elapsed - lastReport >= TimeSpan.FromMilliseconds(100))
                {
                    lastReport = timer.Elapsed;
                    await report(CurrentProgress(total)).ConfigureAwait(false);
                }
            }
        }
        if (received == 0 || total is long expected && received != expected)
            throw new IOException($"更新包下载不完整（{received}/{total} 字节）。");

        File.Move(partial, target);
        if (report != null) await report(CurrentProgress(received)).ConfigureAwait(false);

        Progress CurrentProgress(long? size) =>
            new(received, size, (long)((received - offset) / Math.Max(0.001, timer.Elapsed.TotalSeconds)));
    }
}
