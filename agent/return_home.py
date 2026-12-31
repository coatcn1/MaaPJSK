from pathlib import Path
import traceback

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction

from project_sekai.diagnostics import load_policy
from project_sekai.game_login import login_at_task_start


@AgentServer.custom_action("ProjectSekaiReturnHome")
class ProjectSekaiReturnHome(CustomAction):
    def run(self, context, argv):
        def log(message):
            print(message, flush=True)
            if not context.tasker.stopping:
                context.run_task("ReturnHomeLog", {"ReturnHomeLog": {"focus": {
                    "Node.Action.Succeeded": {"content": message, "display": ["log"]}}}})

        try:
            if context.tasker.stopping:
                return False
            root = Path(__file__).resolve().parents[1]
            load_policy(root)
            result = login_at_task_start(context, root, log, return_home=True)
            return (not context.tasker.stopping and result.get("completed") is True
                    and result.get("phase") == "home_confirmed")
        except InterruptedError:
            return False
        except Exception as error:
            log(f"返回主页未完成，{error}")
            traceback.print_exc()
            return False
