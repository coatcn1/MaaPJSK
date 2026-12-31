#nullable enable
using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net.NetworkInformation;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;

namespace MFAAvalonia.Extensions.MaaFW;

// 每个任务控制器单独保存连接参数。不能使用当前选中的标签页，也不能靠端口算出实例号。
internal sealed record MaaPjskMuMuShutdown(string AdbPath, string Serial, string Config)
{
    internal bool Stop(Action check, Action<string> log)
    {
        var hypervisor = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
            "MuMuVMMVbox", "Hypervisor", "MuMuVMMManage.exe");
        return Stop(hypervisor, Run, port => IPGlobalProperties.GetIPGlobalProperties()
            .GetActiveTcpListeners().Any(endpoint => endpoint.Port == port), Thread.Sleep, check, log);
    }

    internal bool Stop(string hypervisor, Func<string, string[], string> run, Func<int, bool> listening,
        Action<int> pause, Action check, Action<string> log)
    {
        check();
        using var config = JsonDocument.Parse(Config);
        var mu = config.RootElement.GetProperty("extras").GetProperty("mumu");
        var path = mu.GetProperty("path").GetString();
        var index = mu.GetProperty("index").GetInt32();
        var endpoint = Serial.Split(':');
        if (string.IsNullOrEmpty(path) || !Path.IsPathFullyQualified(path) || index < 0 ||
            endpoint.Length != 2 || endpoint[0] != "127.0.0.1" ||
            !ushort.TryParse(endpoint[1], NumberStyles.None, CultureInfo.InvariantCulture, out var port) || port == 0 ||
            !SamePath(AdbPath, Path.Combine(path, "nx_main", "adb.exe")))
            throw new InvalidDataException("无法确认当前连接的 MuMu 安装目录、实例或本机端口");
        string id = index.ToString(CultureInfo.InvariantCulture);
        string manager = Path.Combine(path, "nx_main", "MuMuManager.exe");
        var timer = Stopwatch.StartNew();

        string Command(string file, params string[] args)
        {
            check();
            if (timer.Elapsed >= TimeSpan.FromSeconds(30))
                throw new TimeoutException("等待 MuMu 关机超时");
            return run(file, args);
        }

        (string Version, bool Started) Player()
        {
            using var doc = JsonDocument.Parse(Command(manager, "info", "-v", id));
            var info = doc.RootElement;
            var version = info.GetProperty("android_version").GetString();
            if (info.GetProperty("error_code").GetInt32() != 0 || info.GetProperty("index").ToString() != id ||
                version is not ("12.0" or "15.0"))
                throw new InvalidDataException("MuMu 管理器返回的实例与当前连接不符");
            return (version, info.GetProperty("is_process_started").GetBoolean()
                || info.GetProperty("is_android_started").GetBoolean());
        }

        var player = Player();
        var name = $"MuMuPlayer-{player.Version}-{id}";
        var expected = Path.Combine(path, "vms", name, name + ".nemu");
        bool MissingFromList(string list, Guid? original)
        {
            var rows = Command(hypervisor, "list", list).Split('\n', StringSplitOptions.RemoveEmptyEntries);
            foreach (var row in rows)
            {
                var match = Regex.Match(row.Trim(), "^\"(.+)\" (\\{[0-9a-fA-F-]+\\})$");
                if (!match.Success || !Guid.TryParse(match.Groups[2].Value, out var found) ||
                    match.Groups[1].Value == name || found == original)
                    return false;
            }
            return true;
        }

        // 正常退出会撤销虚拟机注册。单次查询失败不能证明已关机，须同时核对两个列表和端口。
        bool Unregistered(Guid? original) => !listening(port) && MissingFromList("vms", original)
            && MissingFromList("runningvms", original);
        void Confirmed() => log($"已确认 MuMu 实例 {id} 和后台虚拟机关闭，连接端口已释放");
        if (!player.Started && Unregistered(null))
        {
            pause(500);
            if (Player() != player || !Unregistered(null))
                throw new InvalidDataException("关机复核期间 MuMu 实例状态已改变");
            check();
            Confirmed();
            return true;
        }

        // 窗口关闭后，管理器可能已报告未启动，实际虚拟机仍在运行。独立核实虚拟机配置与端口。
        var vm = Command(hypervisor, "showvminfo", name, "--machinereadable");
        var uuid = Field(vm, "UUID");
        if (!Guid.TryParse(uuid, out var key) || key == Guid.Empty || Field(vm, "name") != name ||
            !SamePath(Field(vm, "CfgFile").Replace(@"\\", @"\"), expected) ||
            !Regex.IsMatch(vm, $@"(?m)^Forwarding\(\d+\)=""[^,\r\n]+,tcp,[^,\r\n]*,{port},[^,\r\n]*,5555""\r?$"))
            throw new InvalidDataException("虚拟机目录或端口映射与本次连接不符，已取消关机");

        var originalState = Field(vm, "VMState");
        var stateTime = Field(vm, "VMStateChangeTime");
        if (player.Started || originalState != "poweroff")
        {
            log($"正在关闭本次连接的 MuMu 实例 {id}");
            using var result = JsonDocument.Parse(Command(manager, "control", "-v", id, "shutdown"));
            if (result.RootElement.GetProperty("errcode").GetInt32() != 0)
                log("MuMu 未接受窗口关机请求，正在复核后台状态");
        }
        // 不因命令退出码为零就报告成功。只查询原虚拟机，不对新启动的同号实例补发关机。
        int stable = 0, orphan = 0;
        bool signalled = false;
        for (int i = 0; i < 30; i++)
        {
            check();
            pause(500);
            try
            {
                var current = Player();
                if (current.Version != player.Version)
                    throw new InvalidDataException("MuMu 实例在关机期间发生变化");
                bool missing = !current.Started && Unregistered(key);
                var state = missing ? "" : Command(hypervisor, "showvminfo", key.ToString("D"), "--machinereadable");
                if (!missing && (Field(state, "name") != name || Field(state, "UUID") != uuid))
                    throw new InvalidDataException("后台虚拟机身份已变化，未继续操作");
                var status = missing ? "unregistered" : Field(state, "VMState");
                bool off = !current.Started && (missing || status == "poweroff") && !listening(port);
                stable = off ? stable + 1 : 0;
                if (stable == 2)
                {
                    check();
                    Confirmed();
                    return true;
                }
                // 窗口已经退出、同一轮启动的虚拟机仍连续运行时，给该 UUID 发送一次正常电源键。
                // 不对重启过的同名实例、其他实例或共享服务操作，绝不自动执行断电。
                orphan = !current.Started && originalState == "running" && status == "running" &&
                    Field(state, "VMStateChangeTime") == stateTime ? orphan + 1 : 0;
                if (!signalled && orphan >= 5 && listening(port))
                {
                    signalled = true;
                    log($"MuMu 实例 {id} 的窗口已关闭，正在请求后台虚拟机正常关机");
                    Command(hypervisor, "controlvm", key.ToString("D"), "acpipowerbutton");
                }
            }
            catch (IOException) when (i < 29)
            {
                // 服务切换时控制台可能短暂不可读。清空连续证明，只重查状态。
                stable = orphan = 0;
            }
        }
        log($"未确认 MuMu 实例 {id} 的后台虚拟机退出，未强制结束进程");
        return false;
    }

    private static bool SamePath(string a, string b) =>
        Path.GetFullPath(a).Equals(Path.GetFullPath(b), StringComparison.OrdinalIgnoreCase);

    private static string Field(string data, string name)
    {
        var values = Regex.Matches(data, $@"(?m)^{name}=""([^""\r\n]+)""\r?$");
        if (values.Count != 1) throw new InvalidDataException($"无法确认虚拟机字段 {name}");
        return values[0].Groups[1].Value;
    }

    private static string Run(string file, string[] args)
    {
        var start = new ProcessStartInfo(file)
        {
            UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true,
            RedirectStandardError = true, StandardOutputEncoding = Encoding.UTF8
        };
        foreach (var arg in args) start.ArgumentList.Add(arg);
        using var command = Process.Start(start) ?? throw new IOException("无法启动 MuMu 管理工具");
        var output = command.StandardOutput.ReadToEndAsync();
        var error = command.StandardError.ReadToEndAsync();
        if (!command.WaitForExit(5000))
        {
            // 只结束自己启动的控制台客户端，不结束虚拟机或其他实例。
            command.Kill();
            throw new TimeoutException("MuMu 管理工具未响应");
        }
        if (command.ExitCode != 0 || !output.Wait(1000) || !error.Wait(1000))
            throw new IOException($"MuMu 管理工具未正常完成（退出码 {command.ExitCode}）");
        return output.Result.Trim();
    }
}
