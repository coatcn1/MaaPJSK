from __future__ import annotations

import os
import re
import sys
from pathlib import Path

# MFA 以脚本路径启动 Agent 时，Python 默认不会搜索项目根目录。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _apply_live_defaults() -> None:
    # 直接打开 EXE 时没有启动脚本的环境。任务导入会冻结谱面与校准版本，必须先补齐同一份默认项。
    names = (ROOT / "scripts/live-launch-defaults.txt").read_text(encoding="utf-8-sig").splitlines()
    if not names or any(not re.fullmatch(r"MAAPJSK_[A-Z0-9_]+", name) for name in names):
        raise ValueError("演出默认项清单无效，请检查安装文件。")
    for name in names:
        if os.environ.get(name) != "0":
            os.environ[name] = "1"


_apply_live_defaults()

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
