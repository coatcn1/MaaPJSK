using MFAAvalonia.Extensions.MaaFW;
using System.Text.Json;

internal static class Program
{
    private static void Require(bool ok, string message)
    {
        if (!ok) throw new Exception(message);
    }

    // 虚构的端口和实例号刻意不遵循默认分配公式。测试不创建进程、不连接模拟器。
    private static void Scenario(string mode)
    {
        var root = Path.GetFullPath("Test MuMu");
        var manager = Path.Combine(root, "nx_main", "MuMuManager.exe");
        var config = JsonSerializer.Serialize(new { extras = new { mumu = new { index = 3, path = root } } });
        var serial = mode == "remote" ? "192.0.2.2:18001" : "127.0.0.1:18001";
        var target = new MaaPjskMuMuShutdown(Path.Combine(root, "nx_main", "adb.exe"), serial, config);
        var uuid = Guid.NewGuid().ToString("D");
        const string name = "MuMuPlayer-12.0-3";
        var seconds = 0;
        int shutdown = 0, acpi = 0;
        bool initiallyOff = mode is "off" or "unregistered";
        bool Active() => !initiallyOff && (seconds == 0 || mode == "window");
        bool Running() => !initiallyOff && (seconds == 0 || mode switch
        {
            "normal" or "port" or "removed" or "listed" or "unknown" => false,
            "orphan" => acpi == 0,
            _ => true
        });
        string Run(string file, string[] args)
        {
            var cmd = string.Join(" ", args);
            if (file == manager && cmd == "info -v 3")
                return JsonSerializer.Serialize(new {
                    index = mode == "index" ? "4" : "3", android_version = "12.0",
                    error_code = 0, is_process_started = Active(), is_android_started = Active()
                });
            if (file == manager && cmd == "control -v 3 shutdown")
            {
                shutdown++;
                return "{\"errcode\":0}";
            }
            Require(file == "hypervisor", "未知管理工具");
            var entry = $"\"{name}\" {{{uuid}}}";
            if (cmd == "list vms")
                return mode switch
                {
                    "unregistered" => "",
                    "removed" => $"\"Other\" {{{Guid.NewGuid()}}}",
                    "listed" => "",
                    "unknown" => "unexpected",
                    _ => entry
                };
            if (cmd == "list runningvms")
                return mode == "listed" ? entry : "";
            if (seconds > 0 && mode is "listed" or "unknown" or "removed")
                throw new IOException("虚拟机查询失败");
            if (cmd == $"controlvm {uuid} acpipowerbutton")
            {
                Require(seconds >= 5 && !Active(), "过早触发后台关机");
                acpi++;
                return "";
            }
            Require(cmd == $"showvminfo {(seconds == 0 ? name : uuid)} --machinereadable", "不应作用于其他虚拟机");
            var dir = mode == "path" ? "elsewhere" : "vms";
            var cfg = Path.Combine(root, dir, name, name + ".nemu").Replace(@"\", @"\\");
            var stamp = mode == "restart" && seconds > 0 ? "second" : "first";
            var port = mode == "mapping" ? 18002 : 18001;
            var state = Running() ? "running" : "poweroff";
            return $"name=\"{name}\"\r\nUUID=\"{uuid}\"\r\nCfgFile=\"{cfg}\"\r\n" +
                $"VMState=\"{state}\"\r\nVMStateChangeTime=\"{stamp}\"\r\n" +
                $"Forwarding(0)=\"ADB_PORT,tcp,127.0.0.1,{port},,5555\"\r\n";
        }

        void Check()
        {
            if (mode == "stop" && seconds >= 4) throw new OperationCanceledException();
        }

        bool success = false, rejected = false;
        try
        {
            success = target.Stop("hypervisor", Run, p => p == 18001 && (Running() || mode == "port"),
                _ => seconds++, Check, _ => {});
        }
        catch (InvalidDataException) { rejected = true; }
        catch (IOException) when (mode is "listed" or "unknown" && seconds == 30) { rejected = true; }
        catch (OperationCanceledException) when (mode == "stop") { rejected = true; }
        bool mismatch = mode is "remote" or "index" or "mapping" or "path";
        Require(rejected == (mismatch || mode is "stop" or "listed" or "unknown"), "拒绝条件错误");
        Require(success == (mode is "off" or "normal" or "orphan" or "removed" or "unregistered"), "未确认退出时不能报告成功");
        Require(shutdown == (mismatch || initiallyOff ? 0 : 1), "普通关机请求次数错误");
        Require(acpi == (mode is "orphan" or "stuck" ? 1 : 0), "补充关机请求不符合约束");
        Require(!success || seconds >= (initiallyOff ? 1 : 2), "未连续复核关机结果");
    }

    public static void Main()
    {
        foreach (var mode in new[] { "normal", "off", "orphan", "stuck", "window", "port", "stop",
                     "restart", "remote", "index", "mapping", "path", "unregistered", "removed", "listed", "unknown" })
            Scenario(mode);
        Console.WriteLine("MuMu 关机离线检查通过");
    }
}
