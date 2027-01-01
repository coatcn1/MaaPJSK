from __future__ import annotations

from pathlib import Path
import os

_disabled = False
_full_performance_screenshots = False
_framework_configured = False
_framework_logging_enabled = False
FRAMEWORK_LOGGING_ENV = "MAAPJSK_MAAFW_LOGGING"


def enabled():
    return not _disabled


def full_performance_screenshots_enabled():
    return _full_performance_screenshots or os.environ.get("MAAPJSK_DIAGNOSTIC_FULL_LIFE_FRAMES") == "1"


def framework_logging_enabled():
    return _framework_logging_enabled


def send_task_log(context, node, content):
    print(content, flush=True)
    if context.tasker.stopping:
        return True
    # DirectHit 走 run_task 仍会排队截图。断连时只执行 DoNothing，让进度和中止通知不依赖截图回执。
    focus = {"Node.Action.Succeeded": {"content": content, "display": ["log"]}}
    detail = context.run_action(node, pipeline_override={node: {"focus": focus}})
    return bool(detail and detail.success)


def _warn(message):
    try:
        print(f"警告：{message}", flush=True)
    except Exception:
        # 附加诊断通道故障不能阻断演出清理。
        pass


def configure(disabled: bool, *, framework=True, framework_logging=False, inherit_framework_snapshot=True,
              full_performance_screenshots=False):
    global _disabled, _framework_configured, _framework_logging_enabled, _full_performance_screenshots
    if any(type(value) is not bool for value in (disabled, framework_logging, full_performance_screenshots)):
        raise ValueError("日志开关必须为布尔值")
    if framework and not _framework_configured:
        raw = os.environ.get(FRAMEWORK_LOGGING_ENV) if inherit_framework_snapshot else None
        selected = (not disabled and framework_logging) if raw is None else raw == "1"
        if raw not in (None, "0", "1"):
            _warn("MaaFramework 启动日志快照无效，按关闭处理")
        # 5.10.2 已打开的文件流无法可靠热关闭；GUI 和 Agent 均只在首次初始化应用。
        _framework_configured = True
        _framework_logging_enabled = selected
        try:
            from maa.tasker import Tasker
            from maa.library import Library
            accepted = [Tasker.set_log_dir("./debug" if selected else "")]
            # AgentServer 代理只接受目录；调试图由 GUI 或独立验收主 Tasker 控制。
            if not Library.is_agent_server():
                accepted.extend([Tasker.set_save_draw(False), Tasker.set_save_on_error(selected)])
            if not all(accepted):
                _warn("MaaFramework 未接受文件日志设置，继续启动")
        except Exception as error:
            _warn(f"MaaFramework 文件日志初始化失败：{type(error).__name__}，继续启动")
    _disabled = disabled
    _full_performance_screenshots = full_performance_screenshots


def load_policy(root: Path, *, inherit_framework_snapshot=True):
    from .performance_settings import PerformanceSettings
    settings = PerformanceSettings.load(root / "config/performance-settings.json")
    configure(settings.disable_logging, framework_logging=settings.framework_logging,
              inherit_framework_snapshot=inherit_framework_snapshot,
              full_performance_screenshots=settings.full_performance_screenshots)
    return settings


def make_directory(path: Path, **kwargs):
    if enabled():
        path.mkdir(**kwargs)


def write_json(path, value):
    # 仅诊断调用点使用此入口，配置、谱面索引与业务状态继续严格持久化。
    if enabled():
        from .chart_catalog import _write_json
        _write_json(path, value)
