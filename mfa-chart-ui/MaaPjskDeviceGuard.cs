using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Text.Json;

namespace MFAAvalonia.Extensions.MaaFW;

// 不访问其他控制器或调用 adb。每次连接、排队及关机前重读其他进程当前所选实例。
internal static class MaaPjskDeviceGuard
{
    private const string Unknown = "无法确认其他 MFA 与当前模拟器是否冲突，暂不连接。请核对设备选择。";
    private const string Busy = "该模拟器已被其他 MFA 使用。请选择其他模拟器，或在另一程序退出后重新连接。";

    private static List<string?> OtherRoots()
    {
        var roots = new List<string?>();
        foreach (var name in new[] { "MaaBanGDream", "MFAAvalonia", "MaaPJSK" })
        {
            foreach (var process in Process.GetProcessesByName(name))
            {
                using (process)
                {
                    if (process.Id == Environment.ProcessId) continue;
                    try
                    {
                        roots.Add(Path.GetDirectoryName(process.MainModule?.FileName));
                    }
                    catch (Exception ex) when (ex is System.ComponentModel.Win32Exception or InvalidOperationException
                                                or NotSupportedException)
                    {
                        roots.Add(null);
                    }
                }
            }
        }
        return roots;
    }

    internal static bool HasPeer => OtherRoots().Count != 0;

    private static string Endpoint(string? value)
    {
        var serial = value?.Trim() ?? "";
        if (serial.StartsWith("localhost:", StringComparison.OrdinalIgnoreCase))
            serial = "127.0.0.1:" + serial.Substring("localhost:".Length);
        if (IPEndPoint.TryParse(serial, out var ep) && ep.Port != 0
            && IPAddress.IsLoopback(ep.Address.IsIPv4MappedToIPv6 ? ep.Address.MapToIPv4() : ep.Address))
            return "loopback:" + ep.Port;
        return serial;
    }

    private static string? MuMuInstance(string? config)
    {
        if (string.IsNullOrWhiteSpace(config)) return null;
        using var json = JsonDocument.Parse(config);
        if (!json.RootElement.TryGetProperty("extras", out var extras)
            || !extras.TryGetProperty("mumu", out var mumu)) return null;
        var path = mumu.GetProperty("path").GetString();
        if (string.IsNullOrWhiteSpace(path) || !Path.IsPathFullyQualified(path)
            || !int.TryParse(mumu.GetProperty("index").ToString(), out var index) || index < 0)
            throw new InvalidDataException();
        return Path.TrimEndingDirectorySeparator(Path.GetFullPath(path)) + "#" + index;
    }

    private static (string Serial, string? MuMu) SavedTarget(string root)
    {
        using var settings = JsonDocument.Parse(File.ReadAllText(Path.Combine(root, "appsettings.json")));
        var id = settings.RootElement.TryGetProperty("Instances.LastActive", out var current) ? current.GetString() : null;
        if (string.IsNullOrEmpty(id)) id = "default";
        if (id.Any(c => !char.IsAsciiLetterOrDigit(c) && c != '-' && c != '_')) throw new InvalidDataException();
        using var instance = JsonDocument.Parse(File.ReadAllText(Path.Combine(root, "config", "instances", id + ".json")));
        var adb = instance.RootElement.GetProperty("AdbDevice");
        var config = adb.TryGetProperty("Config", out var info) ? info.ToString() : null;
        return (Endpoint(adb.GetProperty("AdbSerial").GetString()), MuMuInstance(config));
    }

    internal static string? Conflict(string? serial, string? config, IEnumerable<string?>? peers = null)
    {
        try
        {
            foreach (var root in peers ?? OtherRoots())
            {
                if (string.IsNullOrEmpty(root)) return Unknown;
                var target = Endpoint(serial);
                if (target.Length == 0) return "另一个 MFA 正在运行，请先选择空闲的模拟器。";
                var other = SavedTarget(root);
                if (other.Serial.Length == 0) return Unknown;
                // 端口别名或 MuMu 端口重分配都不能让同一台模拟器被两个控制器接管。
                if (StringComparer.OrdinalIgnoreCase.Equals(target, other.Serial)
                    || other.MuMu != null && StringComparer.OrdinalIgnoreCase.Equals(other.MuMu, MuMuInstance(config)))
                    return Busy;
            }
            return null;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException
                                    or ArgumentException or InvalidOperationException or KeyNotFoundException
                                    or JsonException or NotSupportedException or System.ComponentModel.Win32Exception)
        {
            return Unknown;
        }
    }
}
