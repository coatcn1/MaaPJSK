import os
from pathlib import Path
import traceback

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction

from project_sekai.diagnostics import load_policy
from project_sekai.game_login import GameLogin
from project_sekai.maa_device import MaaDevice
from project_sekai.navigator import Navigator
from project_sekai.ocr import LineOcr
from project_sekai.uu_game_start import UuGameStart


def visible_log(context, content):
    print(content, flush=True)
    if not context.tasker.stopping:
        context.run_task("UuGameStartLog", {"UuGameStartLog": {"focus": {
            "Node.Action.Succeeded": {"content": content, "display": ["log"]}}}})


def create_workflow(context, root):
    def stopping():
        return bool(context.tasker.stopping)

    # 加速和游戏登录共用已连接的控制器。再次取远程 controller 可能使之前的代理失效。
    device = MaaDevice(context.tasker.controller)
    config = Path(os.environ.get("MAAPJSK_TEMPLATE_CONFIG", root / "config/maapjsk-templates.json"))
    navigator = Navigator(device, config, stop_requested=stopping)
    login = GameLogin(device, navigator, root / "debug/game-login-runs", startup=True,
                      stop_requested=stopping, log_message=lambda text: visible_log(context, text),
                      ocr=LineOcr(root / "resource/models/song_title_ocr"))
    return UuGameStart(login)


@AgentServer.custom_action("ProjectSekaiUuGameStart")
class ProjectSekaiUuGameStart(CustomAction):
    def run(self, context, argv):
        try:
            if context.tasker.stopping:
                return False
            root = Path(__file__).resolve().parents[1]
            load_policy(root)
            report = create_workflow(context, root).run()
            return (not context.tasker.stopping and report.get("completed") is True
                    and report.get("phase") == "home_confirmed")
        except InterruptedError:
            return False
        except Exception as error:
            if not context.tasker.stopping:
                visible_log(context, f"UU 启动流程中止，{error}")
            traceback.print_exc()
            return False
