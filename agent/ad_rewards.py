import json
import os
from pathlib import Path
import traceback

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction

from project_sekai.ad_rewards import AdRewardPages, AdRewards
from project_sekai.maa_device import MaaDevice
from project_sekai.game_login import GameLogin
from project_sekai.navigator import Navigator


def visible_log(context, content):
    print(content, flush=True)
    if context.tasker.stopping:
        return
    detail = context.run_task("AdRewardsLog", {"AdRewardsLog": {"focus": {
        "Node.Action.Succeeded": {"content": content, "display": ["log"]}}}})
    if not detail or not detail.status.succeeded:
        raise RuntimeError("广告任务日志节点执行失败")


def create_workflow(context, root):
    config = Path(os.environ.get("MAAPJSK_AD_REWARDS_CONFIG", root / "config/ad-rewards-templates.json"))
    if not config.is_file():
        raise RuntimeError("缺少本机广告模板，请先按广告任务说明采样并生成模板")
    device = MaaDevice(context.tasker.controller)
    standard = Path(os.environ.get("MAAPJSK_TEMPLATE_CONFIG", root / "config/maapjsk-templates.json"))
    navigator = Navigator(device, standard, stop_requested=lambda: bool(context.tasker.stopping))
    pages = AdRewardPages(config, root / "resource/models/song_title_ocr", navigator=navigator)
    login = GameLogin(device, navigator, root / "debug/game-login-runs", startup=True,
                      log_message=lambda content: visible_log(context, content),
                      stop_requested=lambda: bool(context.tasker.stopping), ocr_root=root / "resource/models/song_title_ocr")
    return AdRewards(device, pages, root / "debug/ad-rewards-runs", game_login=login,
                     stop_requested=lambda: bool(context.tasker.stopping),
                     log_message=lambda content: visible_log(context, content))


@AgentServer.custom_action("ProjectSekaiAdRewards")
class ProjectSekaiAdRewards(CustomAction):
    def run(self, context, argv):
        try:
            if context.tasker.stopping:
                return False
            from project_sekai.diagnostics import load_policy
            load_policy(Path(__file__).resolve().parents[1])
            # 兼容旧任务队列中的布尔配置，旧值不再降低自动处理能力。
            legacy = json.loads(getattr(argv, "custom_action_param", None) or "{}")
            if (not isinstance(legacy, dict) or set(legacy) - {"enhanced"}
                    or any(type(value) is not bool for value in legacy.values())):
                raise ValueError("广告任务参数无效")
            report = create_workflow(context, Path(__file__).resolve().parents[1]).run()
            if context.tasker.stopping:
                return False
            if not isinstance(report, dict):
                raise RuntimeError("广告任务未返回有效结果，无法确认本次循环完成")
            # 主页复核通过才允许队列继续。跳过不改变报告中的完成状态或奖励记录。
            if (report.get("completed") is False and report.get("skipped") is True
                    and report.get("home_confirmed") is True and report.get("finish_reason") == "cm_unavailable"
                    and not report.get("error") and not report.get("cancelled")):
                return not context.tasker.stopping
            if report.get('completed') is not True:
                reason = report.get('error') or '本次广告点击循环未完整结束'
                visible_log(context, f"广告奖励中止：{reason}")
                return False
            return True
        except InterruptedError:
            return False
        except Exception as error:
            if not context.tasker.stopping:
                try:
                    visible_log(context, f"广告奖励中止：{error}")
                except Exception:
                    traceback.print_exc()
            traceback.print_exc()
            return False
