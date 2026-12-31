from __future__ import annotations

import json
import os
from pathlib import Path
import traceback

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction

from project_sekai.diagnostics import load_policy
from project_sekai.game_login import GameLogin
from project_sekai.maa_device import MaaDevice
from project_sekai.mysekai import MODES, MySekai
from project_sekai.navigator import Navigator
from project_sekai.ocr import LineOcr


def visible_log(context, text):
    print(text, flush=True)
    if not context.tasker.stopping:
        context.run_task("MySekaiLog", {"MySekaiLog": {"focus": {
            "Node.Action.Succeeded": {"content": text, "display": ["log"]}}}})


def create_workflow(context, root):
    device = MaaDevice(context.tasker.controller)
    config = Path(os.environ.get("MAAPJSK_TEMPLATE_CONFIG", root / "config/maapjsk-templates.json"))

    def stopped():
        return bool(context.tasker.stopping)

    nav = Navigator(device, config, stop_requested=stopped)
    login = GameLogin(device, nav, root / "debug/game-login-runs", stop_requested=stopped, startup=True,
                      log_message=lambda text: visible_log(context, text),
                      ocr=LineOcr(root / "resource/models/song_title_ocr"))
    return MySekai(login, root / "debug/mysekai-runs")


@AgentServer.custom_action("ProjectSekaiMySekai")
class ProjectSekaiMySekai(CustomAction):
    def run(self, context, argv):
        try:
            if context.tasker.stopping:
                return False
            options = json.loads(argv.custom_action_param or "{}")
            if not isinstance(options, dict) or set(options) != {"mode"} or options["mode"] not in MODES:
                raise ValueError("请在家园行动中选择有效模式")
            root = Path(__file__).resolve().parents[1]
            load_policy(root)
            report = create_workflow(context, root).run(options["mode"])
            # 已回到主页时允许队列继续。单项目标是否达成仍以报告中的 completed 为准。
            skipped = report.get("skipped") is True and report.get("home_confirmed") is True
            return not context.tasker.stopping and (report.get("completed") is True or skipped)
        except InterruptedError:
            return False
        except Exception as error:
            if not context.tasker.stopping:
                visible_log(context, f"家园行动中止，{error}")
            traceback.print_exc()
            return False
