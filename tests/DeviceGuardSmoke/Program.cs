using System.Text.Json;
using MFAAvalonia.Extensions.MaaFW;

var root = Directory.CreateTempSubdirectory("pjsk-device-guard-");
var count = 0;
try
{
    var instances = root.CreateSubdirectory("config/instances");
    string Config(int index, string path = @"C:\Fake\MuMu") =>
        JsonSerializer.Serialize(new { extras = new { mumu = new { index, path, enable = true } } });
    void Save(string id, string serial, object config) =>
        File.WriteAllText(Path.Combine(instances.FullName, id + ".json"),
            JsonSerializer.Serialize(new { AdbDevice = new { AdbSerial = serial, Config = config } }));
    void Active(string id) => File.WriteAllText(Path.Combine(root.FullName, "appsettings.json"),
        JsonSerializer.Serialize(new Dictionary<string, string> { ["Instances.LastActive"] = id }));
    void Expect(bool allowed, string serial, string config, params string?[] roots)
    {
        var reason = MaaPjskDeviceGuard.Conflict(serial, config, roots);
        if ((reason is null) != allowed) throw new Exception($"check {count + 1}: {reason ?? "unexpected access"}");
        count++;
    }
    const string endpoint = "127.0.0.1:17555";
    const string other = "127.0.0.1:17587";
    Expect(true, "", "");
    Expect(false, other, Config(1), root.FullName);
    Active("second");
    Save("default", other, Config(1));
    Save("second", endpoint, Config(0));
    Expect(false, endpoint, Config(1), root.FullName);
    Expect(false, "localhost:17555", Config(1), root.FullName);
    Expect(false, "[::1]:17555", Config(1), root.FullName);
    Expect(false, other, Config(0, "c:/fake/mumu/"), root.FullName);
    Expect(true, other, Config(1), root.FullName);
    Expect(false, "", Config(1), root.FullName);
    Expect(false, other, Config(1), root.FullName, null);
    Active("default");
    Expect(false, other, Config(1), root.FullName);
    Save("default", endpoint, JsonSerializer.Deserialize<JsonElement>(Config(0)));
    Expect(true, other, Config(1), root.FullName);
    Expect(false, other, Config(0), root.FullName);
    Save("default", endpoint, "{");
    Expect(false, other, Config(1), root.FullName);
    Active("../invalid");
    Expect(false, other, Config(1), root.FullName);
    Console.WriteLine($"Device guard checks passed: {count}");
}
finally
{
    root.Delete(true);
}
