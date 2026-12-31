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
from project_sekai.virtual_live import VirtualLive, parse_time
from scripts.task_wake import TaskWakeScope
from project_sekai.navigator import Navigator
from project_sekai.ocr import LineOcr


def visible_log(context, text):
    print(text, flush=True)
    if not context.tasker.stopping:
        context.run_task("VirtualLiveLog", {"VirtualLiveLog": {"focus": {
            "Node.Action.Succeeded": {"content": text, "display": ["log"]}}}})


def create_workflow(context, root):
    device = MaaDevice(context.tasker.controller)
    config = Path(os.environ.get("MAAPJSK_TEMPLATE_CONFIG", root / "config/maapjsk-templates.json"))

    def stopped():
        return bool(context.tasker.stopping)

    nav = Navigator(device, config, stop_requested=stopped)
    login = GameLogin(device, nav, root / "debug/game-login-runs", stop_requested=stopped,
                      log_message=lambda text: visible_log(context, text),
                      ocr=LineOcr(root / "resource/models/song_title_ocr"))
    return VirtualLive(login, root / "debug/virtual-live-runs")


@AgentServer.custom_action("ProjectSekaiVirtualLive")
class ProjectSekaiVirtualLive(CustomAction):
    def run(self, context, argv):
        try:
            if context.tasker.stopping:
                return False
            options = json.loads(argv.custom_action_param or "{}")
            if not isinstance(options, dict) or set(options) != {"time"}:
                raise ValueError("虚拟演出时间配置错误")
            parse_time(options["time"])
            root = Path(__file__).resolve().parents[1]
            load_policy(root)
            with TaskWakeScope() as wake:
                if os.name == "nt" and not wake.active:
                    raise RuntimeError("无法在等候期间保持系统唤醒")
                report = create_workflow(context, root).run(options["time"])
            return not context.tasker.stopping and report.get("completed") is True
        except InterruptedError:
            return False
        except Exception as error:
            if not context.tasker.stopping:
                visible_log(context, f"虚拟演出中止，{error}")
            traceback.print_exc()
            return False
