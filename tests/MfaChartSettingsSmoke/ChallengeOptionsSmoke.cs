using MFAAvalonia.Extensions.MaaFW;
using MFAAvalonia.Helper.ValueType;
using Newtonsoft.Json.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;

internal static partial class Program
{
    private static void CheckChallengeOptions()
    {
        // 使用固定 MFA 的真实接口读取、子选项初始化与合并逻辑，模拟从已保存的其他队伍切换回来。
        const BindingFlags hidden = BindingFlags.NonPublic | BindingFlags.Static;
        var processor = (MaaProcessor)RuntimeHelpers.GetUninitializedObject(typeof(MaaProcessor));
        typeof(MaaProcessor).GetField("<InstanceId>k__BackingField", BindingFlags.NonPublic | BindingFlags.Instance)!
            .SetValue(processor, "challenge-options-smoke");
        var read = typeof(MaaProcessor).GetMethod("LoadMaaInterfaceRecursive", hidden)!;
        var process = typeof(MaaProcessor).GetMethod("ProcessOptions", BindingFlags.NonPublic | BindingFlags.Instance)!;
        var path = Path.Combine(AppContext.BaseDirectory, "challenge-interface.json");
        var definition = (MaaInterface)read.Invoke(null, [path, null])!;
        var field = typeof(MaaProcessor).GetField("<Interface>k__BackingField", hidden)!;
        // 首次访问视图模型会加载默认接口，须在替换测试接口和保存还原点之前完成。
        _ = processor.ViewModel;
        var original = field.GetValue(null);
        try
        {
            field.SetValue(null, definition);
            // 旧队列即使选过任一模式，重新合并接口后也应保留任务勾选状态并清除旧下拉项。
            var ads = definition.Task!.Single(t => t.Entry == "AdRewards");
            Require(ads.Check == false && ads.Option is not { Count: > 0 }
                && !definition.Option!.ContainsKey("AdPlaybackRecovery"), "广告奖励不再提供处理模式");
            Require(!new DragItemViewModel(ads).IsVisible, "新添加的广告任务不显示设置齿轮");
            var refresh = typeof(TaskLoader).GetMethod("UpdateExistingItem",
                BindingFlags.NonPublic | BindingFlags.Instance)!;
            var loader = new TaskLoader(definition, processor.ViewModel!);
            foreach (int index in new[] { 0, 1 })
            {
                var saved = ads.Clone();
                saved.Check = true;
                saved.Description = "旧版广告处理选项";
                saved.Option = [new MaaInterface.MaaInterfaceSelectOption { Name = "AdPlaybackRecovery", Index = index }];
                var queued = new DragItemViewModel(saved);
                Require(queued.IsVisible, "旧队列样本原先显示设置齿轮");
                refresh.Invoke(loader, [queued, ads, false]);
                Require(queued.IsChecked && !queued.IsVisible && queued.InterfaceItem?.Entry == "AdRewards"
                    && queued.InterfaceItem.Option is not { Count: > 0 }, "旧广告任务自动去除全部模式选项");
            }
            var concert = definition.Task!.Single(t => t.Entry == "VirtualLive");
            var start = concert.Option!.Single();
            TaskLoader.SetDefaultOptionValue(definition, start);
            Require(concert.Check == false && start.Name == "VirtualLiveTime", "虚拟演出独立添加，默认关闭");
            foreach (string expected in new[] { "下一个整点", "20:30", "00:00" })
            {
                if (expected != "下一个整点") start.Data!["StartTime"] = expected;
                var node = new MaaToken();
                process.Invoke(processor, [node, concert.Option, null, null]);
                var merged = JArray.Parse(node.ToString()).Single();
                Require((string?)merged["VirtualLive"]?["custom_action_param"]?["time"] == expected,
                    "默认整点与手填时间按原字符串传入虚拟演出");
            }
            var garden = definition.Task!.Single(t => t.Entry == "MySekai");
            var mode = garden.Option!.Single();
            TaskLoader.SetDefaultOptionValue(definition, mode);
            Require(garden.Check == false && mode.Index == 0, "家园任务独立添加，默认日常巡回");
            string[] modes = ["daily", "talk", "record", "gather", "gather_reserve", "pickup"];
            for (int index = 0; index < modes.Length; index++)
            {
                mode.Index = index;
                var node = new MaaToken();
                process.Invoke(processor, [node, garden.Option, null, null]);
                var merged = JArray.Parse(node.ToString()).Single();
                Require((string?)merged["MySekai"]?["custom_action_param"]?["mode"] == modes[index],
                    "家园行动使用当前选项，不能沿用上次模式");
            }
            var task = definition.Task!.Single(t => t.Entry == "ChallengeChartLive");
            var options = task.Option!;
            foreach (var option in options) TaskLoader.SetDefaultOptionValue(definition, option);
            var team = options.Single(o => o.Name == "ChallengeChartLiveTeam");
            var reward = options.Single(o => o.Name == "ChallengeChartLiveReward");
            Require(reward.Index == 0, "挑战自选奖励默认选钻石");
            var cases = definition.Option![team.Name!]!.Cases!;
            Require(task.Check == false && team.Index == 0 && cases.Count == 6, "挑战任务默认关闭，提供六个队伍");
            for (int i = 0; i < cases.Count; i++)
            {
                team.Index = i;
                reward.Index = i % 2;
                TaskLoader.SetDefaultOptionValue(definition, team);
                var name = cases[i].Option!.Single();
                var character = team.SubOptions!.Single(o => o.Name == name);
                var members = definition.Option[name].Cases!;
                Require(character.Index == 0 && members.Count == (i == 0 ? 6 : 4), "只展开当前队伍的角色列表");
                character.Index = members.Count - 1;
                var model = new MaaToken();
                process.Invoke(processor, [model, options, null, null]);
                var parameters = JArray.Parse(model.ToString()).SelectMany(layer => ((JObject)layer).Properties())
                    .Select(p => p.Value["custom_action_param"]!).ToList();
                Require(parameters.Count == 5
                        && (string?)parameters.Single(p => p["reward"] != null)["reward"] == (i % 2 == 0 ? "crystal" : "manual")
                        && (string?)parameters.Single(p => p["team"] != null)["team"] == cases[i].Name
                        && (string?)parameters.Single(p => p["character"] != null)["character"] == members.Last().Name,
                    "切换队伍后只下发对应的角色，保留奖励、选曲和难度");
            }
        }
        finally
        {
            field.SetValue(null, original);
        }
    }
}
