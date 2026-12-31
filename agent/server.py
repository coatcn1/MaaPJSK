from __future__ import annotations

import sys
from pathlib import Path

# MFA 以脚本路径启动 Agent 时，Python 默认不会搜索项目根目录。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# Windows 上 MaaFramework 导入时会调用 platform.system()。WMI 服务无响应会让所有任务
# 卡在注册前。仅在本进程首次加载 platform 时使用标准库的无 WMI 分支，随后恢复模块搜索。
if sys.platform == "win32" and "platform" not in sys.modules and "_wmi" not in sys.modules:
    sys.modules["_wmi"] = None
    try:
        import platform  # noqa: F401
    finally:
        sys.modules.pop("_wmi", None)

from maa.agent.agent_server import AgentServer
from maa.tasker import Tasker
from project_sekai.diagnostics import load_policy

# 自定义动作注册也会调用 Agent 原生库；注册前应用策略，避免启动时先生成文件日志。
load_policy(ROOT)

import uu_game_start  # noqa: F401
import return_home  # noqa: F401
import auto_live  # noqa: F401
import solo_live  # noqa: F401
import cooperative_live  # noqa: F401
import one_shot_live  # noqa: F401
import mysekai  # noqa: F401
import virtual_live  # noqa: F401
import ad_rewards  # noqa: F401


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Maa Agent socket id is required")
    load_policy(ROOT)
    AgentServer.start_up(sys.argv[-1])
    AgentServer.join()
    AgentServer.shut_down()


if __name__ == "__main__":
    main()
