from __future__ import annotations

import json
import os
from pathlib import Path
import traceback

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction

from project_sekai.maa_device import MaaDevice
from project_sekai.game_login import login_at_task_start
from project_sekai.solo_live import SoloLive
from project_sekai.challenge_live import ChallengeLive, TEAMS, validate_character
from project_sekai.challenge_rewards import REWARD_MODES
from project_sekai.performance_settings import PerformanceSettings
from project_sekai.failure_summary import attach_failure_summary, finish_failure_summary
from project_sekai.calibration import CalibrationProfiles, CalibrationRunner, environment_signature


_SETTINGS: dict[int, dict] = {}
_CHALLENGE_SETTINGS: dict[int, dict] = {}


def load_performance(root: Path):
    settings = PerformanceSettings.load(root / "config/performance-settings.json")
    override = os.environ.get("MAAPJSK_TEST_PERFORMANCE_JSON")
    if override:
        # 独立验收入口以环境传递一次性快照，实际保存的用户设置不被改写。
        temporary = json.loads(override)
        if temporary.get("bonus_consumption") != 0 and os.environ.get("MAAPJSK_TEST_ALLOW_STAMINA") != "1":
            raise ValueError("独立验收只允许 0 体力")
        settings = PerformanceSettings.from_options(temporary)
        if settings.engine not in {"legacy", "native"} or not -300 <= settings.touch_offset_ms <= 300:
            raise ValueError("独立验收演奏设置无效")
    from project_sekai.diagnostics import configure
    configure(settings.disable_logging, full_performance_screenshots=settings.full_performance_screenshots)
    return settings


def tap_feedback_options(settings):
    if settings.engine == "native" and getattr(settings, "tap_feedback_enabled", False):
        return {"tap_feedback_initial_step_ms": settings.tap_feedback_initial_step_ms}
    return {}


def create_workflow(context, root: Path, *, challenge=None):
    config = Path(os.environ.get("MAAPJSK_TEMPLATE_CONFIG", root / "config/maapjsk-templates.json"))
    chart_config = json.loads((root / "config/chart-sync.json").read_text(encoding="utf-8-sig"))
    device = MaaDevice(context.tasker.controller)
    workflow_type = ChallengeLive if challenge else SoloLive
    reports = "challenge-chart-runs" if challenge else "solo-chart-runs"
    workflow = workflow_type(device, config, Path(chart_config["output_root"]),
                             root / "resource/models/song_title_ocr", root / "debug" / reports,
                             stop_requested=lambda: bool(context.tasker.stopping),
                             log_message=lambda message: visible_log(context, message),
                             **(challenge or {}))
    # MaaFramework 5.10.2 再取远程 controller 会替换旧代理；登录与演奏必须共用同一设备句柄。
    login_at_task_start(context, root, lambda message: visible_log(context, message), device=device)
    return workflow


def task_id(argv) -> int:
    value = getattr(argv.task_detail, "task_id", None)
    if not isinstance(value, int) or value <= 0:
        raise ValueError("单人谱面演出缺少当前任务 ID")
    return value


def validate_option(key: str, value):
    if key == "difficulty" and value in {"easy", "normal", "hard", "expert", "master", "append"}:
        return value
    if key == "song_mode" and value in {"current", "random", "specified"}:
        return value
    if key == "song_name" and isinstance(value, str) and value.strip():
        return value.strip()
    if key == "bonus_consumption" and value == "current":
        return value
    if key == "recovery_mode" and value in {"off", "small", "large"}:
        return value
    if key in {"count", "offset_ms", "bonus_consumption", "recovery_count"} and not isinstance(value, bool) and re_integer(value):
        number = int(value)
        if ((key == "count" and 1 <= number <= 999) or (key == "offset_ms" and -300 <= number <= 300)
                or (key == "bonus_consumption" and 0 <= number <= 10)
                or (key == "recovery_count" and 1 <= number <= 99)):
            return number
    raise ValueError(f"单人谱面选项无效：{key}")


def re_integer(value) -> bool:
    import re
    return bool(re.fullmatch(r"-?\d+", str(value)))


def visible_log(context, content: str):
    print(content, flush=True)
    if context.tasker.stopping:
        return
    detail = context.run_task("SoloChartLiveLog", {"SoloChartLiveLog": {"focus": {
        "Node.Action.Succeeded": {"content": content, "display": ["log"]}}}})
    if not detail or not detail.status.succeeded:
        raise RuntimeError("单人谱面任务日志节点执行失败")


@AgentServer.custom_action("ProjectSekaiSoloLiveConfig")
class ProjectSekaiSoloLiveConfig(CustomAction):
    settings = _SETTINGS
    label = "单人谱面"

    def validate(self, identifier, key, value):
        return validate_option(key, value)

    def run(self, context, argv) -> bool:
        identifier = None
        try:
            identifier = task_id(argv)
            if context.tasker.stopping:
                self.settings.pop(identifier, None)
                return False
            options = json.loads(argv.custom_action_param or "{}")
            if len(options) != 1:
                raise ValueError("每个配置节点必须只提供一项选项")
            key, value = next(iter(options.items()))
            validated = self.validate(identifier, key, value)
            if key == "difficulty":
                # 入口重置本任务数据；不复用上一局或其他 MFA 任务的难度配置。
                self.settings[identifier] = {"difficulty": validated}
            else:
                self.settings[identifier][key] = validated
            return True
        except Exception as error:
            if identifier is not None:
                self.settings.pop(identifier, None)
            print(f"{self.label}设置失败：{error}", flush=True)
            return False


@AgentServer.custom_action("ProjectSekaiChallengeLiveConfig")
class ProjectSekaiChallengeLiveConfig(ProjectSekaiSoloLiveConfig):
    settings = _CHALLENGE_SETTINGS
    label = "挑战演出"

    def validate(self, identifier, key, value):
        if key == "reward" and value in REWARD_MODES:
            return value
        if key == "team" and isinstance(value, str) and value in TEAMS:
            return value
        if key == "character":
            validate_character(self.settings[identifier].get("team"), value)
            return value
        if key in {"difficulty", "song_mode", "song_name"}:
            return validate_option(key, value)
        raise ValueError(f"挑战演出选项无效：{key}")


@AgentServer.custom_action("ProjectSekaiSoloLive")
class ProjectSekaiSoloLive(CustomAction):
    config = _SETTINGS
    challenge = False
    label = "单人谱面演出"

    def run(self, context, argv) -> bool:
        workflow = None
        settings = None
        summary = None
        outcome = 'failed'
        try:
            settings = self.config.pop(task_id(argv), None)
            if context.tasker.stopping:
                return False
            if settings is None:
                raise ValueError(f"{self.label}缺少本次任务配置")
            expected_keys = {"difficulty", "song_mode"}
            expected_keys.update({"team", "character", "reward"} if self.challenge else {"count", "recovery_mode"})
            if settings.get("song_mode") == "specified":
                expected_keys.add("song_name")
            if set(settings) - (set() if self.challenge else {"recovery_count"}) != expected_keys:
                raise ValueError(f"{self.label}任务配置不完整")
            root = Path(__file__).resolve().parents[1]
            performance = load_performance(root)
            retry_limit = getattr(performance, 'play_failure_retry_count', 0)
            if self.challenge:
                validate_character(settings["team"], settings["character"])
                settings.update(count=1, recovery_mode="off")
            summary = attach_failure_summary(root, getattr(argv, 'custom_action_param', ''),
                                             'challenge' if self.challenge else 'solo', retry_limit)
            if summary is not None:
                summary.update({'target_rounds': settings['count']})
            if self.challenge:
                workflow = create_workflow(context, root, challenge={
                    "team": settings["team"], "character": settings["character"], "reward": settings["reward"]})
                # 当天没有挑战机会时无需校准配置或指定曲目，不应让这些检查阻断后面的任务。
                if not workflow.check_daily():
                    outcome = 'stopped' if context.tasker.stopping else 'succeeded'
                    return outcome == 'succeeded'
            else:
                workflow = create_workflow(context, root)
            if summary is not None:
                workflow.failure_retry_changed = summary.update
            profile = None
            if performance.engine == "native" and performance.use_calibration_profile:
                environment = environment_signature(workflow.device)
                profile = CalibrationProfiles(root / "config/calibration-profiles").load(environment, settings["difficulty"])
                if profile is None:
                    raise RuntimeError(f"当前设备的 {settings['difficulty'].upper()} 尚无已验证 Native 校准配置，请先运行 Native 谱面校准任务")
            offset = performance.touch_offset_ms + (profile["offset_ms"] if profile else 0)
            tap_options = tap_feedback_options(performance)
            feedback_status = f"开（首次 {tap_options['tap_feedback_initial_step_ms']} ms）" if tap_options else "关"
            visible_log(context, f"演奏设置：{performance.engine}；实际触控偏移 {offset} ms；"
                        f"{'已加载校准配置' if profile else '使用手动偏移'}；判定反馈微调：{feedback_status}；"
                        f"演出失败重试 {retry_limit} 次")
            workflow.run(settings["count"], settings["difficulty"], settings["song_mode"], offset,
                         bonus_consumption=0 if self.challenge else performance.bonus_consumption,
                         recovery_mode=settings["recovery_mode"],
                         recovery_count=settings.get("recovery_count", 1), engine=performance.engine,
                         latency_offsets=profile.get("latency_offsets", {}) if profile else None,
                         calibration_profile=profile,
                         play_failure_retry_count=retry_limit,
                         **tap_options,
                         **({"song_name": settings["song_name"]} if settings["song_mode"] == "specified" else {}))
            outcome = 'succeeded'
            return True
        except InterruptedError:
            outcome = 'stopped'
            return False
        except Exception as error:
            if not context.tasker.stopping:
                completed = getattr(workflow, 'performed_rounds', 0) if workflow else 0
                count = settings.get("count", 0) if settings else 0
                try:
                    report = getattr(workflow, "last_report", {}) if workflow else {}
                    identity = (report.get("final_identity") or report.get("ready_identity")
                                or report.get("preparation_identity") or report.get("selection_identity", {}))
                    title = identity.get("title")
                    difficulty = report.get("requested_difficulty", settings.get("difficulty") if settings else None)
                    details = []
                    if title:
                        details.append(f"歌曲 {title}，{str(difficulty).upper()}" if difficulty else f"歌曲 {title}")
                    playback = report.get("playback", {})
                    if playback.get("executed_actions") is not None and playback.get("planned_actions") is not None:
                        details.append(f"输入已执行 {playback['executed_actions']} / {playback['planned_actions']}")
                    if report.get("playback_error"):
                        details.append(f"原输入异常：{report['playback_error']}")
                    if report.get("settlement_error"):
                        details.append(f"结算异常：{report['settlement_error']}")
                    details.append(str(error))
                    visible_log(context, f"{self.label}中止：已完成 {completed} / 总数 {count}；{'；'.join(details)}")
                except Exception:
                    traceback.print_exc()
            traceback.print_exc()
            return False
        finally:
            if not finish_failure_summary(summary, workflow, 'stopped' if context.tasker.stopping else outcome):
                return False


@AgentServer.custom_action("ProjectSekaiChallengeLive")
class ProjectSekaiChallengeLive(ProjectSekaiSoloLive):
    config = _CHALLENGE_SETTINGS
    challenge = True
    label = "挑战演出"


@AgentServer.custom_action("ProjectSekaiNativeCalibration")
class ProjectSekaiNativeCalibration(CustomAction):
    def run(self, context, argv) -> bool:
        try:
            if context.tasker.stopping:
                return False
            options = _SETTINGS.pop(task_id(argv))
            if set(options) != {"difficulty", "song_mode"}:
                raise ValueError("Native 校准任务配置不完整")
            root = Path(__file__).resolve().parents[1]
            performance = load_performance(root)
            recovery = json.loads(os.environ.get("MAAPJSK_TEST_RECOVERY_JSON", '{"mode":"off","count":1}'))
            if recovery.get("mode", "off") != "off" and os.environ.get("MAAPJSK_TEST_ALLOW_ITEMS") != "1":
                raise ValueError("校准验收用药未获授权")
            workflow = create_workflow(context, root)
            runner = CalibrationRunner(workflow, CalibrationProfiles(root / "config/calibration-profiles"),
                                       environment_signature(workflow.device), performance, root / "debug/calibration-runs",
                                       test_bonus_consumption=performance.bonus_consumption,
                                       initial_offset_ms=int(os.environ["MAAPJSK_TEST_INITIAL_OFFSET_MS"])
                                       if os.environ.get("MAAPJSK_TEST_PERFORMANCE_JSON") and os.environ.get("MAAPJSK_TEST_INITIAL_OFFSET_MS") else None,
                                       test_recovery_mode=recovery.get("mode", "off"), test_recovery_count=recovery.get("count", 1))
            runner.run(options["difficulty"], options["song_mode"])
            return True
        except InterruptedError:
            return False
        except Exception as error:
            if not context.tasker.stopping:
                try:
                    visible_log(context, f"Native 校准中止：{error}")
                except Exception:
                    traceback.print_exc()
            traceback.print_exc()
            return False
