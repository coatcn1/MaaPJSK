from __future__ import annotations

from collections import deque
from dataclasses import asdict
from datetime import datetime
import csv
import ctypes
import json
import os
from pathlib import Path
import re
import time
from uuid import uuid4

import cv2
import numpy as np

from .diagnostics import write_json as _write_json, make_directory, enabled
from .chart_player import compile_touches
from .life_monitor import LifeDepleted, LifeGuard, ZeroLifeTemplate
from .failure_retry import FailureRetryBudget
from .five_vs_five import FiveVsFivePages
from .game_login import GameLogin
from .live_end import LIFE_HUD_AREA, LiveEndGuard, blank_transition, input_finished, release_finished
from .live_exit import background_game as exit_to_emulator_home
from .navigator import ENTRY_RESTART_AFTER, Navigator
from .solo_live import LiveResult, SoloLive, confirm_native_startup_margin, is_light_mode
from .song_identity import (COOPERATIVE_DIFFICULTIES, FIVE_VS_FIVE_POINTS,
                            cooperative_difficulty_selected, read_image, write_image)
from .sus_chart import parse_sus


JUDGEMENTS = ("perfect", "great", "good", "bad", "miss")
# 两个横幅模板取自 (137, 280, 970, 395)。保留动画余量，避免每帧为全屏匹配分配多张积分图。
LIVE_BANNER_AREA = (80, 225, 1180, 480)
# 仅按开场保留的 32 张 720p BGR 帧估算，不为检查本身预分配内存。
OPENING_FRAME_BYTES = 32 * 720 * 1280 * 3
PAGE_AREAS = {
    "home": (1127, 620, 1272, 694),
    "title_screen": (528, 590, 752, 646),
    "cooperative_room": (730, 178, 1040, 275),
    "cooperative_matching": (60, 10, 342, 62),
    "cooperative_member_waiting": (40, 340, 1240, 385),
    "cooperative_member_decided": (1030, 638, 1220, 695),
    "cooperative_shuffle": (860, 575, 1145, 665),
    "cooperative_select": (982, 504, 1168, 585),
    "cooperative_ready": (933, 555, 1118, 633),
    "cooperative_cancel": (933, 555, 1118, 633),
    "cooperative_disbanded": (460, 335, 830, 388),
    "cooperative_disbanded_dialog": (482, 310, 797, 363),
    "cooperative_disbanded_dialog_ok": (509, 380, 773, 469),
    "cooperative_personal_result": (133, 388, 282, 607),
    "cooperative_result_banner": (118, 202, 992, 339),
    "cooperative_total_score": (733, 467, 874, 515),
    "playing": (1190, 10, 1256, 80),
}
ENTRY_WAIT_SECONDS = 60
ROOM_WAIT_SECONDS = 180
MATCHING_STAGES = {"matching", "team", "opponent"}
# 组队、匹配对手与普通协力的提名、抽选互斥，共用同一进展和恢复时钟。
ROOM_STAGE_RANK = {"matching": 0, "team": 1, "opponent": 2, "select": 1, "shuffle": 2, "ready": 3, "cancel": 4}
PLAY_OBSERVATION_INTERVAL = 2.0
ENTRY_NOTICE_WAIT_SECONDS = 20
ENTRY_RECOVERY_WAIT_SECONDS = 120
ROOM_SEARCH_WAIT_SECONDS = 20
RUNTIME_RECOVERY_WAIT_SECONDS = 120
BONUS_RECOVERY_WAIT_SECONDS = 60
COOPERATIVE_LIFE_BAR = (1008, 48, 1177, 56)


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64)]


def available_commit_bytes():
    # Windows 可能仍有空闲物理内存却已用尽提交额度。读不到时不推断为零。
    if os.name == "nt":
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullAvailPageFile
    return None


class CooperativePlaybackInterrupted(RuntimeError):
    """未完成谱面输入时，连续确认实际已转入同一非演奏页面。"""


class RoomIdleTimeout(RuntimeError):
    """房内连续无正向进展超过期限；清理后仅在明确安全房内页允许 ESC 恢复。"""


class RuntimeRecoveryExhausted(RuntimeError):
    """普通恢复已耗尽安全预算；终态不得被外层重试或报告写入重新吞回等待。"""


class CooperativeEntryRestricted(RuntimeRecoveryExhausted):
    """游戏明确临时限制多人功能；终止批次，不进入恢复或重匹配。"""


class EntryRecoveryExhausted(RuntimeRecoveryExhausted):
    """从未请求入房且无谱面输入的入口恢复耗尽，不能再次转入普通无限等待。"""


class RoomDisbanded(RuntimeError):
    """仅在匹配、选曲、准备及加载阶段允许返回房间选择后重匹配。"""


class RoomMatchingTimeout(RoomDisbanded):
    """成员房间等待超时，确认安全退出后继续匹配原房型。"""


class MissingCooperativeChart(ValueError):
    """实际抽选歌曲在本地缺谱或资源校验失败，不派发谱面输入。"""


def append_cooperative_result_index(root, directory, report):
    if not enabled():
        return
    identity = report.get("resolved_identity") or report.get("preparation_identity", {})
    values = report.get("judgements", report.get("partial_judgements", {}))
    playback = (report.get("playback") or {})
    row = {"run": directory.name, "started_at": report["started_at"], "room": report["room"],
           "song_id": identity.get("song_id"), "title": identity.get("title"),
           "difficulty": identity.get("difficulty", report["requested_difficulty"]), "completed": report.get("completed", False),
           "live_status": report.get("live_status", "unknown"), "result_status": report.get("result_status", "not_available"),
           "error": report.get("error"),
           **{key: values.get(key) for key in (*JUDGEMENTS, "total", "perfect_rate", "hit_rate",
                                             "combo", "score", "late", "fast", "flick", "total_matches_chart")},
           **{key: playback.get(key) for key in ("planned_actions", "sent_actions", "executed_actions", "release_confirmed")}}
    path = root / "results.csv"
    rows = []
    if path.is_file() and path.stat().st_size > 0:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        # 同局可能先保存结算异常，再在安全回主页后确认完成；原子替换该行，不能遗留旧失败状态。
        rows = [item for item in rows if item.get("run") != directory.name]
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(row)
    temporary.replace(path)


class CooperativeNavigator(Navigator):
    five_vs_five: FiveVsFivePages | None = None

    def __init__(self, device, base_config: Path, cooperative_config: Path, **kwargs):
        super().__init__(device, base_config, **kwargs)
        config = json.loads(cooperative_config.read_text(encoding="utf-8-sig"))
        for name, relative in config["templates"].items():
            if not name.startswith("cooperative_"):
                raise ValueError("协力模板不得覆盖单人模板")
            self.templates[name] = read_image(cooperative_config.parent / relative)
        missing = (set(PAGE_AREAS) - {"playing", "cooperative_member_decided", "cooperative_shuffle"} | {"life_hud"}) - self.templates.keys()
        if missing:
            raise ValueError(f"缺少协力模板：{', '.join(sorted(missing))}；请先生成本机协力模板")
        self.zero_life_template = (ZeroLifeTemplate(self.templates["life_zero_value"])
                                   if "life_zero_value" in self.templates else None)

    def match(self, frame, name, area=None):
        # 共用回复流程在公房匹配前执行；其返回页名称仍为 prepare，实际证据来自房间选择页。
        if name == "prepare":
            name = "cooperative_room"
        if name == "cooperative_room" and self.five_vs_five is not None:
            return float(self.five_vs_five.room_visible(frame)), (0, 0)
        if area is None and name in {"live_clear", "live_failed"}:
            area = LIVE_BANNER_AREA
        return super().match(frame, name, area or PAGE_AREAS.get(name))

    def live_entry_visible(self, frame, page):
        return (super().live_entry_visible(frame, page)
                and (self.five_vs_five is None or not self.five_vs_five.matching_stage(frame)))

    def bonus_notice_amount(self, frame):
        if self.five_vs_five is None:
            return None
        amount = self.five_vs_five.bonus_notice_amount(frame)
        if (amount and self.match(frame, "playing")[0] < self.threshold
                and self.match(frame, "life_hud", LIFE_HUD_AREA)[0] < self.threshold):
            return amount
        return None

    def _bonus_return_visible(self, frame):
        batch = getattr(self, "recovery_evidence", {})
        return (super()._bonus_return_visible(frame)
                or bool(batch.get("ok_requested") and batch.get("expected_increase")
                        and self.bonus_notice_amount(frame) == batch["expected_increase"]))

    def _dismiss_bonus_notice(self, reason):
        if self.five_vs_five is None:
            return super()._dismiss_bonus_notice(reason)
        return self.close_room_bonus_notice(self.recovery_evidence["expected_increase"], reason)

    def close_room_bonus_notice(self, amount, reason, *, check_wait=None):
        deadline = time.monotonic() + (10 if check_wait is None else BONUS_RECOVERY_WAIT_SECONDS)
        next_back, interval = 0., 1.
        while time.monotonic() < deadline:
            self._check_stop()
            if check_wait is not None:
                check_wait()
            frame = self.device.screenshot()
            if self.match(frame, "cooperative_room")[0] >= self.threshold:
                return frame
            if time.monotonic() >= next_back and self.bonus_notice_amount(frame) == amount:
                self.log_message(f"{reason}，复核已恢复 {amount} 点体力的横幅后按 ESC")
                self.device.preflight()
                # 日志、设备检查期间提示可能消失。不能把关闭提示的 BACK 发到选房页。
                fresh = self.device.screenshot()
                if self.bonus_notice_amount(fresh) == amount:
                    self._check_stop()
                    if check_wait is not None:
                        check_wait()
                    if time.monotonic() >= deadline:
                        break
                    # 持续遮挡时逐步拉长按键间隔，画面复查、停止和超时判断不能跟着延迟。
                    next_back = time.monotonic() + interval
                    interval = min(15., interval * 2)
                    try:
                        self.device.back()
                    except InterruptedError:
                        raise
                    except (OSError, RuntimeError) as error:
                        # 回执丢失时可能已关闭，只有再次看见同一横幅才允许重试。
                        self.log_message(f"关闭体力提示的回执异常，重新检查画面，{error}")
            time.sleep(.25)
        raise TimeoutError("体力回复完成提示尚未关闭，将重新确认画面，不再用药")

    def ensure_auto(self, enabled):
        self._check_stop()
        if enabled:
            raise ValueError("协力没有游戏内 AUTO 入口，只能按本地谱面演奏")


class CooperativeLive(SoloLive):
    five_vs_five: FiveVsFivePages | None = None

    def __init__(self, device, template_config: Path, cooperative_config: Path, chart_root: Path,
                 model_root: Path, report_root: Path, *, stop_requested=lambda: False, log_message=print):
        super().__init__(device, template_config, chart_root, model_root, report_root,
                         stop_requested=stop_requested, log_message=log_message)
        self.navigator = CooperativeNavigator(device, template_config, cooperative_config,
                                             stop_requested=stop_requested, log_message=log_message,
                                             bonus_reader=self.read_available_bonus)
        self.current_report = None
        self.matched = False
        self.entry_notice_guard = os.environ.get("MAAPJSK_COOPERATIVE_ENTRY_NOTICE_GUARD") != "0"
        self.room_search_guard = os.environ.get("MAAPJSK_COOPERATIVE_ROOM_SEARCH_GUARD") != "0"

    def score(self, frame, page):
        return self.navigator.match(frame, page, PAGE_AREAS.get(page))[0]

    def guard_room(self, frame):
        if (self.score(frame, "cooperative_disbanded") >= self.navigator.threshold
                or self.score(frame, "cooperative_disbanded_dialog") >= self.navigator.threshold
                or (self.matched and self.score(frame, "cooperative_room") >= self.navigator.threshold)):
            raise RoomDisbanded("房间已解散，等待返回房间选择页")

    def return_after_disbanded(self, report, directory):
        deadline = time.monotonic() + 20
        recovery = report.setdefault("room_recovery", {"dialog_detected": False, "ok_clicked": False,
                                                       "returned_to_room": False})
        last_notice_click = None

        def observe_notice_closed(frame):
            if blank_transition(frame):
                return
            if self.score(frame, "cooperative_disbanded") >= self.navigator.threshold:
                recovery["notice_dismissed"] = False
            elif recovery.get("notice_click_requested", False) and room_return_confirmed(frame):
                # 转场或一次负匹配不是关闭证明；确认无横幅的实际房间选择页才记成功。
                recovery["notice_dismissed"] = True

        def room_return_confirmed(frame):
            # 卡片可在提示后方先出现，阻挡输入的横幅或弹窗消失后才算返回成功。
            if getattr(self, "room_search_guard", False):
                return self.unique_room_destination(frame)
            return (not blank_transition(frame)
                    and self.score(frame, "cooperative_room") >= self.navigator.threshold
                    and self.score(frame, "cooperative_disbanded") < self.navigator.threshold
                    and self.score(frame, "cooperative_disbanded_dialog") < self.navigator.threshold)

        while time.monotonic() < deadline:
            self.navigator._check_stop()
            frame = self.screenshot()
            observe_notice_closed(frame)
            if blank_transition(frame):
                self.pause(.15)
                continue
            if room_return_confirmed(frame):
                recovery["returned_to_room"] = True
                return
            if self.score(frame, "playing") >= self.navigator.threshold:
                raise RuntimeError("房间恢复时已进入演奏，拒绝点击确认或重匹配")
            if self.score(frame, "cooperative_disbanded") >= self.navigator.threshold:
                recovery["dialog_detected"] = True
                recovery.setdefault("notice_dismissed", False)
                recovery.setdefault("notice_click_count", 0)
                recovery.setdefault("notice_back_count", 0)
                count = recovery.setdefault("notice_dismiss_request_count", 0)
                if (not recovery["notice_dismissed"] and count < 3
                        and (last_notice_click is None or time.monotonic() - last_notice_click >= 1)):
                    self.safe_log("成员退出：关闭 (105) 横幅后等待房间选择页")
                    # 用户确认横幅点击和 BACK 都可关闭：首请求点击，持续横幅才有限使用 BACK。
                    confirmation = self.screenshot()
                    observe_notice_closed(confirmation)
                    if self.score(confirmation, "playing") >= self.navigator.threshold:
                        raise RuntimeError("房间恢复时已进入演奏，拒绝点击确认或重匹配")
                    if room_return_confirmed(confirmation):
                        recovery["returned_to_room"] = True
                        return
                    if self.score(confirmation, "cooperative_disbanded") >= self.navigator.threshold:
                        write_image(directory / "room-disbanded-notice.png", confirmation)
                        # 日志和编码可能跨过转场，必须在它们完成后再用新帧确认输入对象。
                        confirmation = self.screenshot()
                        observe_notice_closed(confirmation)
                        self.navigator._check_stop()
                        if time.monotonic() >= deadline:
                            break
                        if self.score(confirmation, "playing") >= self.navigator.threshold:
                            raise RuntimeError("房间恢复时已进入演奏，拒绝点击确认或重匹配")
                        if room_return_confirmed(confirmation):
                            recovery["returned_to_room"] = True
                            return
                        if (blank_transition(confirmation)
                                or self.score(confirmation, "cooperative_disbanded") < self.navigator.threshold):
                            self.pause(.15)
                            continue
                        last_notice_click = time.monotonic()
                        recovery["notice_click_requested"] = True
                        recovery["notice_dismiss_request_count"] = count + 1
                        method = "tap" if count == 0 else "back"
                        recovery.setdefault("notice_dismiss_requests", []).append({"at": last_notice_click, "method": method})
                        if method == "tap":
                            recovery["notice_click_count"] += 1
                            self.device.tap(640, 360)
                        else:
                            recovery["notice_back_count"] += 1
                            self.device.back()
            if self.score(frame, "cooperative_disbanded_dialog") >= self.navigator.threshold:
                recovery["dialog_detected"] = True
                if (not recovery["ok_clicked"]
                        and self.score(frame, "cooperative_disbanded_dialog_ok") >= self.navigator.threshold):
                    self.safe_log("成员房间已解散：确认 OK 后等待房间选择页")
                    # 日志可能阻塞；确认文字和按钮必须在实际点击前的同一张新帧上都成立。
                    confirmation = self.screenshot()
                    if (self.score(confirmation, "cooperative_disbanded_dialog") >= self.navigator.threshold
                            and self.score(confirmation, "cooperative_disbanded_dialog_ok") >= self.navigator.threshold):
                        write_image(directory / "room-disbanded-dialog.png", confirmation)
                        confirmation = self.screenshot()
                        self.navigator._check_stop()
                        if time.monotonic() >= deadline:
                            break
                        if self.score(confirmation, "playing") >= self.navigator.threshold:
                            raise RuntimeError("房间恢复时已进入演奏，拒绝点击确认或重匹配")
                        if room_return_confirmed(confirmation):
                            recovery["returned_to_room"] = True
                            return
                        if (blank_transition(confirmation)
                                or self.score(confirmation, "cooperative_disbanded_dialog") < self.navigator.threshold
                                or self.score(confirmation, "cooperative_disbanded_dialog_ok") < self.navigator.threshold):
                            self.pause(.15)
                            continue
                        self.device.tap(640, 425)
                        recovery["ok_clicked"] = True
            # 横幅只有限重试，带 OK 的确认弹窗仍只点一次；实际房间选择页才算恢复。
            self.pause(.15)
        write_image(directory / "room-recovery-timeout.png", frame)
        raise TimeoutError("房间解散后未返回房间选择页，停止重匹配")

    def return_after_matching_timeout(self, report, directory):
        playback = (self.current_report or {}).get("playback")
        if playback is not None and (playback.get("sent_actions", 0) or not release_finished(self.current_report)):
            raise RuntimeError("已有谱面输入或触点释放未确认，禁止退出成员房间重匹配")
        recovery = report.setdefault("room_recovery", {"dialog_detected": False, "ok_clicked": False,
                                                       "returned_to_room": False})
        recovery.update(reason="member_matching_timeout", exit_method="member_back_button", exit_limit=3)
        recovery.setdefault("exit_clicks", 0)
        recovery.setdefault("selection_arrived", False)
        recovery.setdefault("exit_unavailable_observed", False)
        deadline = recovery.setdefault("exit_deadline", time.monotonic() + 20)
        captured = False
        if time.monotonic() >= deadline:
            raise TimeoutError("成员房间退出的 20 秒恢复期限已耗尽，保留任务等待用户处理")

        def destination(frame):
            if blank_transition(frame):
                return None
            if not self.recovery_hud_absent(frame):
                raise RuntimeError("成员房间恢复时出现演奏 HUD，拒绝退出房间或重匹配")
            if self.score(frame, "cooperative_room") >= self.navigator.threshold:
                recovery["returned_to_room"] = True
                return "room"
            if self.score(frame, "playing") >= self.navigator.threshold:
                raise RuntimeError("成员房间恢复时已进入演奏，拒绝退出房间或重匹配")
            if self.score(frame, "cooperative_select") >= self.navigator.threshold:
                # 退出请求可能与满员转场竞争；尚未确认离房时继续原房间，不能结束正在推进的演出。
                recovery["selection_arrived"] = True
                return "selection"
            if (self.score(frame, "cooperative_disbanded") >= self.navigator.threshold
                    or self.score(frame, "cooperative_disbanded_dialog") >= self.navigator.threshold):
                raise RoomDisbanded("成员匹配恢复期间房间已解散，改用解散提示恢复")
            return None

        while time.monotonic() < deadline:
            self.check_runtime_stop()
            frame = self.screenshot()
            arrived = destination(frame)
            if arrived == "room":
                write_image(directory / "matching-room-return.png", frame)
                return None
            if arrived == "selection":
                return frame
            if recovery["exit_clicks"] < recovery["exit_limit"] and self.member_room_can_leave(frame):
                if not captured:
                    write_image(directory / "matching-timeout-before-exit.png", frame)
                    captured = True
                self.safe_log(f"成员匹配超时：点击返回箭头 {recovery['exit_clicks'] + 1}/{recovery['exit_limit']}")
                # 满员后 MATCHING 标题仍在；输入前的新帧还须确认空位及返回按钮可用。
                frame = self.screenshot()
                arrived = destination(frame)
                if arrived == "room":
                    write_image(directory / "matching-room-return.png", frame)
                    return None
                if arrived == "selection":
                    return frame
                if self.member_room_can_leave(frame):
                    self.check_runtime_stop()
                    if time.monotonic() >= deadline:
                        break
                    recovery["exit_clicks"] += 1
                    self.device.tap(43, 43)
                    self.pause(1)
                    continue
            if (self.score(frame, "cooperative_matching") >= self.navigator.threshold
                    and not self.member_room_can_leave(frame)):
                recovery["exit_unavailable_observed"] = True
            # 满员或返回不可用时等待原房间选歌；退出成功必须以实际房间选择页证明。
            self.pause(.15)
        write_image(directory / "matching-room-recovery-timeout.png", frame)
        raise TimeoutError("成员匹配超时后未返回房间选择页，停止重匹配")

    def member_room_can_leave(self, frame):
        if blank_transition(frame) or not self.recovery_hud_absent(frame):
            return False
        if self.score(frame, "cooperative_matching") < self.navigator.threshold:
            return False
        if any(self.score(frame, page) >= self.navigator.threshold for page in
               ("cooperative_select", "cooperative_ready", "cooperative_cancel", "cooperative_disbanded_dialog")):
            return False
        waiting = self.score(frame, "cooperative_member_waiting") >= self.navigator.threshold
        decided = ("cooperative_member_decided" in self.navigator.templates
                   and self.score(frame, "cooperative_member_decided") >= max(.90, self.navigator.threshold))
        if not (waiting or decided):
            return False
        # 归一化模板分数不能区分白色可用与灰色禁用按钮；另核对返回圆底的亮度覆盖。
        button = frame[17:68, 17:69]
        return np.mean(np.all(button > 225, axis=2)) >= .4

    def wait_page(self, page, timeout=30, *, guard=True):
        deadline = time.monotonic() + timeout
        frame = None
        while time.monotonic() < deadline:
            frame = self.screenshot()
            if guard:
                self.guard_room(frame)
            if (self.score(frame, page) >= self.navigator.threshold
                    and (page != "cooperative_room" or not getattr(self, "room_search_guard", False)
                         or self.unique_room_destination(frame))):
                return frame
            if self.score(frame, "cooperative_matching") >= self.navigator.threshold:
                self.matched = True
            if self.score(frame, "playing") >= self.navigator.threshold:
                raise RuntimeError("准备流程已进入演奏，未确认歌曲或错过首音，拒绝从中途派发输入")
            self.pause(.15)
        if frame is not None:
            if page == "cooperative_select" and guard:
                # 截止时再取帧，避免用最后一张等待画面退出刚进入选曲的正常房间。
                frame = self.screenshot()
                self.guard_room(frame)
                if self.score(frame, page) >= self.navigator.threshold:
                    return frame
                if self.score(frame, "playing") >= self.navigator.threshold:
                    raise RuntimeError("选曲等待结束时已进入演奏，拒绝退出房间或从中途派发输入")
            write_image(self.current_directory / f"timeout-{page}.png", frame)
            if (page == "cooperative_select" and guard
                    and self.score(frame, "cooperative_matching") >= self.navigator.threshold):
                self.matched = True
                raise RoomMatchingTimeout(f"成员房间等待选曲超过 {timeout} 秒，返回房间选择页重匹配")
        raise TimeoutError(f"协力等待 {page} 超时，停止本轮")

    def tap_page(self, page, x, y, reason):
        frame = self.screenshot()
        report = getattr(self, "current_report", None)
        if page in {"home", "live_menu"} and self.handle_entry_restriction(
                frame, report if report is not None else {}, getattr(self, "current_directory", None)):
            return frame
        self.guard_room(frame)
        if self.score(frame, page) < self.navigator.threshold:
            raise RuntimeError(f"{reason}前页面已改变，拒绝使用过期页面点击")
        if page == "cooperative_room" and getattr(self, "room_search_guard", False) and not self.unique_room_destination(frame):
            raise RuntimeError("房间选择页不唯一或仍有入房前搜索，拒绝重复加入")
        if page in {"home", "live_menu"}:
            if not self.recovery_hud_absent(frame):
                raise RuntimeError("主页入口出现演奏 HUD，拒绝点击")
            if not self.entry_page_visible(frame, page):
                raise RuntimeError("主页或 LIVE 菜单入口存在页面冲突，拒绝点击")
        self.navigator.tap(x, y, reason)
        return frame

    def entry_page_visible(self, frame, page):
        other = "live_menu" if page == "home" else "home"
        return (not blank_transition(frame) and self.recovery_hud_absent(frame)
                and self.score(frame, page) >= self.navigator.threshold
                and self.score(frame, other) < self.navigator.threshold
                and (self.five_vs_five is None or not self.five_vs_five.matching_stage(frame))
                and all(self.score(frame, name) < self.navigator.threshold for name in
                        ("cooperative_room", "cooperative_matching", "cooperative_select", "cooperative_ready",
                         "cooperative_cancel", "cooperative_disbanded", "cooperative_disbanded_dialog",
                         "song_select", "recovery_dialog")))

    def advance_live_entry(self, frame, report):
        # 入口点击可能只关闭一层剧情提示。计数用于记录和触发恢复，不能代替到达下一页的证据。
        state = self.entry_navigation
        if time.monotonic() - state.get("last_request", float("-inf")) < 1.:
            return
        for page, counter, x, y, label in (("home", "entry_request_count", 1194, 649, "主页 Live"),
                                          ("live_menu", "menu_request_count", 907, 235, "多人 Live")):
            if not self.entry_page_visible(frame, page):
                continue
            count = getattr(self, counter, 0)
            if (count >= ENTRY_RESTART_AFTER and not state.get("restart_attempted")
                    and self.entry_navigation_scope(report)):
                # 发送前占用，重建报告或丢失回执不能重复强停。仅确认重新登录后开新导航窗口。
                state.update(restart_attempted=True, restart_page=page)
                if self.navigator.restart_stalled_entry(page, eligible=lambda: self.entry_navigation_scope(report)) is True:
                    state["home_after_restart"] = True
                    self.entry_deadline = time.monotonic() + ENTRY_WAIT_SECONDS
                    self.safe_log("已回到主页，继续当前协力目标，已演出次数不变")
                return
            setattr(self, counter, count + 1)
            state[page + "_requests"] = count + 1
            if count and (count == 3 or count % 5 == 0):
                self.safe_log(f"仍在{label}，继续尝试进入下一页（第 {count + 1} 次）")
            try:
                self.tap_page(page, x, y, label)
            finally:
                # 点击回执异常后也保留最小间隔，避免跨报告重试时连点。
                state["last_request"] = time.monotonic()
            return

    def handle_previous_bonus_notice(self, frame, report):
        # 前次任务可能在到账后被停止。只收起明确的完成横幅，不把它计入本次消费。
        if self.five_vs_five is None or not self.entry_navigation_scope(report):
            return False
        amount = self.navigator.bonus_notice_amount(frame)
        if type(amount) is not int or amount <= 0:
            return False
        self.navigator.close_room_bonus_notice(amount, "关闭选房页遗留的体力回复提示")
        return True

    def open_rooms(self):
        if (getattr(self, "resume_selection", False)
                or getattr(self, "resume_stage", None) in {"team", "opponent", "select", "shuffle", "ready", "cancel"}):
            return
        self.matched = False
        if not hasattr(self, "entry_navigation"):
            self.entry_navigation = {}
        report = getattr(self, "current_report", None)
        if report is None:
            report = {}
        report["entry_navigation"] = self.entry_navigation
        if getattr(self, "entry_deadline", None) is None:
            self.entry_deadline = time.monotonic() + ENTRY_WAIT_SECONDS
        while True:
            self.check_runtime_stop()
            frame = self.screenshot()
            if self.handle_previous_bonus_notice(frame, report):
                if time.monotonic() >= self.entry_deadline:
                    raise TimeoutError("协力入口 60 秒内未确认体力横幅已消失，重新核对选房页")
                continue
            if self.handle_entry_restriction(
                    frame, report, getattr(self, "current_directory", None)):
                if time.monotonic() >= self.entry_deadline:
                    raise TimeoutError("协力入口未在 60 秒内确认，保留本局等待安全恢复")
                continue
            if (getattr(self, "entry_notice_guard", False)
                    and self.handle_entry_notice(frame, self.current_report or {}, self.current_directory)):
                continue
            if (getattr(self, "room_search_guard", False)
                    and self.handle_room_search(frame, self.current_report or {}, self.current_directory)):
                continue
            if not blank_transition(frame) and self.recovery_hud_absent(frame):
                if self.room_destination(frame):
                    # 实际到达房间选择页才结束这次入口计时；同目标的按钮请求预算继续保留。
                    self.entry_deadline = None
                    self.entry_notice_disqualified = True
                    return frame
                if time.monotonic() >= self.entry_deadline:
                    raise TimeoutError("主页到多人房间选择超过 60 秒，保留本局等待安全恢复")
                self.advance_live_entry(frame, report)
            if time.monotonic() >= self.entry_deadline:
                raise TimeoutError("协力入口未在 60 秒内确认，保留本局等待安全恢复")
            self.pause(.25)

    def entry_restriction_visible(self, frame):
        if (frame.shape[:2] != (720, 1280) or blank_transition(frame)
                or not self.recovery_hud_absent(frame)
                or any(self.score(frame, page) >= self.navigator.threshold for page in
                       ("home", "live_menu", "cooperative_room", "cooperative_matching", "cooperative_select",
                        "cooperative_shuffle", "cooperative_ready", "cooperative_cancel"))):
            return False
        labels = (((380, 303, 890, 332), "他のお客様に迷惑がかかる行為が検出されたため、"),
                  ((330, 330, 940, 358), "複数プレイヤーによるライブ機能を一時制限させて頂きます。"),
                  ((460, 373, 650, 408), "機能制限解除まで"))
        # 半透明提示遮住菜单模板；只接受原位置三处完整正文，不根据倒计时推断解禁。
        for box, expected in labels:
            reading = self.ocr.read(frame, box)
            if reading.confidence < .95 or re.sub(r"\s+", "", reading.text) != expected:
                return False
        return True

    def handle_entry_restriction(self, frame, report, directory):
        if (not getattr(self, "entry_notice_guard", False) or not hasattr(self, "ocr")
                or not self.entry_notice_scope(report)
                or not self.entry_restriction_visible(frame)):
            return False
        self.check_runtime_stop()
        self.pause(.25)
        fresh = self.screenshot()
        self.check_runtime_stop()
        if (not self.entry_notice_scope(report)
                or not self.entry_restriction_visible(fresh)):
            # 首帧出现浮层就禁止本轮点击；消失后只能由下一轮新帧重新决定。
            return True
        message = "游戏已临时限制多人 Live 功能，当前协力批次已停止；请在游戏内确认限制状态后重新启动任务"
        report["entry_restriction"] = {"confirmed": True, "frames": 2, "automatic_retry": False,
                                       "unlock_time_inferred": False, "message": message}
        if enabled():
            try:
                write_image(directory / "entry-restriction.png", fresh)
            except OSError as error:
                report["entry_restriction"]["evidence_error"] = str(error)
        raise CooperativeEntryRestricted(message)

    def entry_notice_scope(self, report):
        return getattr(self, "entry_notice_guard", False) and self.entry_navigation_scope(report)

    def entry_navigation_scope(self, report):
        playback = report.get("playback")
        return (not getattr(self, "entry_notice_disqualified", False)
                and getattr(self, "join_request_count", 0) == 0
                and getattr(self, "join_deadline", None) is None
                and not getattr(self, "matched", False) and not getattr(self, "room_progress", None)
                and not report.get("attempts")
                and report.get("bonus", {}).get("availability") != "insufficient"
                and report.get("recovery", {}).get("status") != "started"
                and not getattr(self, "resume_selection", False) and not getattr(self, "resume_stage", None)
                and not any(report.get(key) for key in
                            ("joined_room", "ready_confirmed", "skipped_after_input", "death_confirmed", "cancelled"))
                and report.get("phase") not in {"playing", "settlement"}
                and getattr(self, "pending_native_player", None) is None
                and (playback is None or (playback.get("sent_actions", 0) == 0
                     and playback.get("executed_actions", 0) == 0 and release_finished(report))))

    def entry_notice_state(self, report):
        # 状态属于真实入口事件，报告重建、截图失败和失败回执均不得刷新预算。
        if not hasattr(self, "entry_notice_recovery"):
            self.entry_notice_recovery = {"requests": 0, "closed": False}
        report["entry_notice_recovery"] = self.entry_notice_recovery
        return self.entry_notice_recovery

    def observe_entry_scope(self, frame, report):
        if not self.entry_notice_scope(report):
            return
        if (self.room_destination(frame) or not self.recovery_hud_absent(frame)
                or any(self.score(frame, page) >= self.navigator.threshold for page in
                       ("cooperative_matching", "cooperative_select", "cooperative_shuffle",
                        "cooperative_ready", "cooperative_cancel"))):
            # 房间选择正向到达后入口已完成；后续资源等待及用户手动进房均沿原生命周期。
            self.entry_notice_disqualified = True

    def check_entry_recovery_deadline(self, report, error):
        if not self.entry_notice_scope(report):
            return
        self.check_runtime_stop()
        state = self.entry_notice_state(report)
        deadline = state.setdefault("recovery_deadline", time.monotonic() + ENTRY_RECOVERY_WAIT_SECONDS)
        if time.monotonic() >= deadline:
            report.setdefault("error", f"{type(error).__name__}: {error}")
            report["entry_recovery_error"] = "未曾请求入房且零谱面输入的协力入口恢复超过 120 秒，已停止任务，请处理当前页面后重新开始"
            raise EntryRecoveryExhausted(report["entry_recovery_error"])

    def handle_entry_notice(self, frame, report, directory):
        self.observe_entry_scope(frame, report)
        if not self.entry_notice_scope(report):
            return False
        state = self.entry_notice_state(report)
        if state["closed"]:
            return False
        login = getattr(self, "entry_notice_login", None)
        if login is None:
            login = self.entry_notice_login = GameLogin(
                self.device, self.navigator, self.report_root, stop_requested=self.stop_requested,
                log_message=self.safe_log, ocr=getattr(self, "ocr", None))

        def notice(image):
            return (not blank_transition(image) and self.recovery_hud_absent(image)
                    and self.score(image, "title_screen") < self.navigator.threshold
                    and self.clear_navigation_overlay(image) and login.known_notice(image))

        def home(image):
            return (not blank_transition(image) and self.recovery_hud_absent(image)
                    and self.score(image, "home") >= self.navigator.threshold
                    and all(self.score(image, page) < self.navigator.threshold for page in
                            (set(PAGE_AREAS) - {"home"}) | {"live_menu", "song_select", "prepare", "recovery_dialog"})
                    and not login.known_notice(image))

        # 请求回执不证明公告关闭；必须两张明确且唯一的主页，并重新通过环境预检。
        if state["requests"] and home(frame):
            self.pause(.25)
            fresh = self.device.screenshot()
            self.check_runtime_stop()
            self.observe_entry_scope(fresh, report)
            if self.entry_notice_scope(report) and home(fresh):
                if not login.foreground():
                    return False
                self.device.preflight()
                self.check_runtime_stop()
                state.update(closed=True, closed_at=time.monotonic(), home_confirmation_frames=2)
                self.entry_deadline = time.monotonic() + ENTRY_WAIT_SECONDS
                self.recovery_state(report, directory, "entry_notice_closed")
                return True
            return False
        if not notice(frame):
            return False
        deadline = state.setdefault("deadline", time.monotonic() + ENTRY_NOTICE_WAIT_SECONDS)
        now = time.monotonic()
        if now >= deadline or state["requests"] >= 3:
            return False
        if now - state.get("last_request", float("-inf")) < 1:
            self.pause(.25)
            return True
        self.check_runtime_stop()
        # 证据和日志可能阻塞；所有写入完成后重新取帧，不能沿用写入前的公告输入。
        if enabled():
            try:
                write_image(directory / f"entry-notice-{state['requests'] + 1}.png", frame)
            except OSError as evidence_error:
                state["evidence_error"] = str(evidence_error)
        self.recovery_state(report, directory, "waiting_entry_notice")
        self.safe_log("协力入口确认お知らせ公告，准备有限 BACK；尚未入房且无谱面输入")
        self.check_runtime_stop()
        if not login.foreground():
            return False
        fresh = self.device.screenshot()
        self.observe_entry_scope(fresh, report)
        if not self.entry_notice_scope(report) or not notice(fresh) or not login.foreground():
            return False
        self.check_runtime_stop()
        if time.monotonic() >= deadline or not self.entry_notice_scope(report):
            return False
        state["requests"] += 1
        state["last_request"] = time.monotonic()
        # 先消耗请求预算，ACK 异常也不能重复请求；原始恢复错误由上层保留。
        self.device.back()
        self.pause(.25)
        return True

    def room_search_scope(self, report, *, initial=False):
        playback = report.get("playback")
        joins = getattr(self, "join_request_count", 0)
        state = getattr(self, "room_search_recovery", None) or {}
        active = (joins > 0 and getattr(self, "join_deadline", None) is not None
                  or joins == 0 and not report.get("attempts") and (initial or state.get("inherited_search")))
        return (getattr(self, "room_search_guard", False)
                and active
                and not getattr(self, "matched", False) and not getattr(self, "room_progress", None)
                and not getattr(self, "resume_selection", False) and not getattr(self, "resume_stage", None)
                and getattr(self, "pending_native_player", None) is None
                and report.get("bonus", {}).get("availability") != "insufficient"
                and report.get("recovery", {}).get("status") != "started"
                and not any(report.get(key) for key in
                            ("joined_room", "ready_confirmed", "skipped_after_input", "death_confirmed", "cancelled"))
                and not any(attempt.get("join_confirmed_page") is not None
                            and not attempt.get("room_recovery", {}).get("returned_to_room")
                            for attempt in report.get("attempts", []))
                and report.get("phase") not in {"playing", "settlement"}
                and (playback is None or (playback.get("sent_actions", 0) == 0
                     and playback.get("executed_actions", 0) == 0 and release_finished(report))))

    def room_search_visible(self, frame):
        if (not getattr(self, "room_search_guard", False) or frame.shape[:2] != (720, 1280)
                or blank_transition(frame) or not self.recovery_hud_absent(frame)
                or any(self.score(frame, page) >= self.navigator.threshold
                       for page in (set(PAGE_AREAS) - {"cooperative_room", "playing"}) | {"live_menu", "song_select"})):
            return False
        # 标题左侧的音量条会随音乐变化，混入 OCR 会让同一搜索页在 ESC 前复查时失配。
        labels = (((674, 95, 840, 136), "SELECTROOM"),
                  ((508, 223, 775, 263), "ルームを探しています…"),
                  ((579, 436, 704, 477), "キャンセル"))
        for box, expected in labels:
            reading = self.ocr.read(frame, box)
            text = re.sub(r"\s+", "", reading.text)
            if box == labels[1][0] and text.endswith("..."):
                text = text[:-3] + "…"
            if reading.confidence < .85 or text != expected:
                return False
        if self.five_vs_five is not None and not self.five_vs_five.free_match_label(frame):
            return False
        # 白色圆角胶囊须来自原位置的真实连通轮廓；文字或亮度均值不能构造取消按钮。
        hsv = cv2.cvtColor(frame[412:501, 505:775], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 0, 220), (179, 35, 255))
        buttons = []
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, width, height = cv2.boundingRect(contour)
            if (190 <= width <= 235 and 45 <= height <= 63
                    and 625 <= 505 + x + width / 2 <= 655
                    and 446 <= 412 + y + height / 2 <= 467
                    and .88 <= cv2.contourArea(contour) / (width * height) <= .97):
                buttons.append(contour)
        return len(buttons) == 1

    def room_search_state(self, report):
        state = getattr(self, "room_search_recovery", None)
        if state is None:
            state = self.room_search_recovery = {"requests": 0, "search_cancel_confirmed": False,
                                                "join_request": getattr(self, "join_request_count", 0)}
        report["room_search_recovery"] = state
        return state

    @staticmethod
    def waiting_for_bonus(report):
        return (report.get("recovery", {}).get("status") == "started"
                or report.get("bonus", {}).get("availability") == "insufficient"
                and not report.get("runtime_resource_ready"))

    def runtime_recovery_exempt(self, report):
        return (getattr(self, "pending_native_player", None) is not None
                or report.get("playback") is not None and not release_finished(report)
                or report.get("death_confirmed") or report.get("cancelled"))

    def runtime_terminal(self, report, reason):
        self.check_runtime_stop()
        if self.runtime_recovery_exempt(report):
            return
        report.update(completed=False, runtime_recovery_error=reason, task_state="runtime_recovery_exhausted")
        raise RuntimeRecoveryExhausted(reason)

    def check_memory_failure(self, report, error):
        if isinstance(error, MemoryError) or (isinstance(error, cv2.error) and error.code == cv2.Error.StsNoMem):
            # 系统已拒绝分配内存，继续截图、编码或重匹配会加重压力。停止和未完成的释放仍优先。
            report.setdefault("error", f"{type(error).__name__}: {error}")
            stage = "结算" if report.get("phase") == "settlement" else "任务"
            detail = str(error) if "available_commit_bytes" in report else f"协力{stage}时电脑内存不足"
            self.runtime_terminal(report, f"{detail}，已停止本批次。请先释放电脑内存并检查模拟器状态")

    def check_runtime_recovery_deadline(self, report, error, *, enforce=True):
        waiting_bonus = self.waiting_for_bonus(report)
        self.check_runtime_stop()
        now = time.monotonic()
        state = getattr(self, "runtime_recovery_episode", None)
        if self.runtime_recovery_exempt(report):
            if state is not None:
                state.setdefault("suspended_at", now)
            return
        if waiting_bonus:
            # 不重复消费不等于无限等待。体力核对有独立期限，截图、日志或重试失败均不能续期。
            if state is not None:
                state.setdefault("suspended_at", now)
            wait = report.setdefault("bonus_recovery_wait", {"started_at": now, "last_notice": now})
            elapsed = now - wait["started_at"]
            if enforce and elapsed >= BONUS_RECOVERY_WAIT_SECONDS:
                self.runtime_terminal(report, "体力回复复查已达 60 秒，仍无法确认到账或恢复选房页，"
                                      "已停止任务并保留本批记录，未追加饮料")
            if now - wait["last_notice"] >= 15:
                wait["last_notice"] = now
                self.safe_log(f"体力回复仍在复查，已等待 {int(elapsed)} 秒，不重复用药")
            return
        progress = getattr(self, "room_progress", {})
        rank = ROOM_STAGE_RANK.get(progress.get("stage"), -1)
        joins = getattr(self, "join_request_count", 0)
        # 报告重建和同阶段反复失败不是新进展；只有真实新入房请求或严格前进的房内阶段开新窗口。
        if state is None or joins > state["join_request"] or rank > state["stage_rank"]:
            state = self.runtime_recovery_episode = {"started_at": now, "deadline": now + RUNTIME_RECOVERY_WAIT_SECONDS,
                                                     "join_request": joins, "stage_rank": rank}
        if "suspended_at" in state:
            state["deadline"] += now - state.pop("suspended_at")
        report["runtime_recovery_episode"] = state
        report.setdefault("error", f"{type(error).__name__}: {error}")
        # 原房内无进展时钟及其有限 ESC 窗口先完成，不能被共同 120 秒抢先截断。
        if progress.get("stage") in MATCHING_STAGES and now < progress.get("deadline", 0) + ROOM_SEARCH_WAIT_SECONDS:
            return
        login = getattr(self, "settlement_login", None)
        if login is not None and not getattr(self, "settlement_login_completed", False):
            login_deadline = getattr(self, "settlement_login_budget_deadline", getattr(login, "_deadline", None))
            if isinstance(login_deadline, (int, float)) and now < login_deadline:
                return
        if enforce and now >= state["deadline"]:
            self.runtime_terminal(report, "协力普通恢复连续 120 秒没有新的安全进展，已停止任务，请处理当前页面后重新开始")

    def unique_room_destination(self, frame):
        return (self.room_destination(frame)
                and all(self.score(frame, page) < self.navigator.threshold
                        for page in (set(PAGE_AREAS) - {"cooperative_room", "playing"}) | {"live_menu", "song_select"}))

    def handle_room_search(self, frame, report, directory):
        if (not self.room_search_scope(report) and self.room_search_scope(report, initial=True)
                and self.room_search_visible(frame)):
            # 新任务可能继承用户停止后仍存在的搜索；记录外来事件，不伪造本次入房请求或重建其等待期。
            state = self.room_search_state(report)
            state.update(inherited_search=True, observed_on_start=True, observed_at=time.monotonic())
            self.entry_notice_disqualified = True
        if not self.room_search_scope(report):
            return False
        state = self.room_search_state(report)
        if state["search_cancel_confirmed"]:
            return False
        login = GameLogin(self.device, self.navigator, self.report_root,
                          stop_requested=self.stop_requested, log_message=self.safe_log)
        # 点击可能没有生效，也可能漏掉很短的搜索动画。单次入房超时后双帧确认选房页即可再试。
        expired = getattr(self, "join_deadline", None) is not None and time.monotonic() >= self.join_deadline
        if ("observed_at" in state or expired) and self.unique_room_destination(frame):
            self.pause(.25)
            fresh = self.device.screenshot()
            self.check_runtime_stop()
            if self.room_search_scope(report) and self.unique_room_destination(fresh) and login.foreground():
                self.device.preflight()
                self.check_runtime_stop()
                if not self.room_search_scope(report):
                    return False
                state.update(search_cancel_confirmed=True, confirmed_at=time.monotonic(), room_confirmation_frames=2)
                self.join_deadline = None
                self.recovery_state(report, directory, "search_cancel_confirmed")
                return True
            return False
        if not self.room_search_visible(frame):
            return False
        state.setdefault("observed_at", time.monotonic())
        report["entry_search_observed"] = True
        # 正向搜索只记观察；不能确认入房，也不能刷新原来的 60 秒。
        if not state.get("inherited_search") and time.monotonic() < self.join_deadline:
            return False
        deadline = state.setdefault("deadline", time.monotonic() + ROOM_SEARCH_WAIT_SECONDS)
        if time.monotonic() >= deadline:
            self.runtime_terminal(report, "入房前搜索取消超过 20 秒，未确认返回房间选择页，已停止任务")
            return False
        # ESC 正常返回后只等页面变化。取消动画可能超过一秒，再按会退出刚返回的房间选择页。
        if state.get("back_sent"):
            self.pause(.25)
            return True
        if state["requests"] >= 3:
            self.runtime_terminal(report, "入房前搜索取消的三次请求均异常，未确认安全返回，已停止任务")
            return False
        if time.monotonic() - state.get("last_request", float("-inf")) < 1:
            self.pause(.25)
            return True
        if enabled():
            try:
                write_image(directory / f"room-search-{state['requests'] + 1}.png", frame)
            except OSError as evidence_error:
                state["evidence_error"] = str(evidence_error)
        self.recovery_state(report, directory, "waiting_room_search")
        reason = "新任务检测到遗留搜索" if state.get("inherited_search") else "入房前搜索已超过 60 秒"
        self.safe_log(f"{reason}，准备 ESC 取消本次搜索，确认回到选房页后继续匹配")
        self.check_runtime_stop()
        if not login.foreground():
            return False
        fresh = self.device.screenshot()
        if not self.room_search_scope(report) or not self.room_search_visible(fresh) or not login.foreground():
            return False
        self.check_runtime_stop()
        if time.monotonic() >= deadline or not self.room_search_scope(report):
            return False
        state["requests"] += 1
        state["last_request"] = time.monotonic()
        self.device.back()
        state["back_sent"] = True
        self.pause(.25)
        return True

    def safe_log(self, message):
        # 日志 IPC 不是游戏状态证据，失效时仍保留可取消的恢复流程。
        try:
            self.log(message)
        except Exception:
            pass

    def check_runtime_stop(self):
        if self.stop_requested():
            raise InterruptedError("用户已停止协力")
        self.navigator._check_stop()

    def check_operation_wait(self, report, key, label, error, *, seconds=30):
        # 清理、写盘和死亡退出不能借用普通导航的暂停条件，否则连报错也会被无限推迟。
        self.check_runtime_stop()
        now = time.monotonic()
        waits = report.setdefault("operation_waits", {})
        state = waits.setdefault(key, {"started_at": now, "next_log": now})
        elapsed = now - state["started_at"]
        if elapsed >= seconds:
            reason = f"{label}连续 {seconds} 秒未完成，已停止任务，{error}"
            report.update(runtime_recovery_error=reason, task_state="runtime_recovery_exhausted")
            self.safe_log(reason)
            raise RuntimeRecoveryExhausted(reason)
        if now >= state["next_log"]:
            self.safe_log(f"{label}未完成，已等待 {int(elapsed)} 秒，继续复查，{error}")
            state["next_log"] = now + 10.

    def recovery_state(self, report, directory, state, error=None, *, destination=None):
        self.check_memory_failure(report, error)
        if state == "waiting_release":
            self.check_operation_wait(report, "release", "本轮触点释放",
                                      report.get("release_error", "未取得当前释放证明，禁止页面操作"))
        if state == "ready":
            self.check_runtime_recovery_deadline(report, error or report.get("error", "普通恢复"), enforce=False)
            episode = getattr(self, "runtime_recovery_episode", None)
            if episode is not None:
                returned = episode.setdefault("returned_destinations", [])
                if destination in returned:
                    self.check_runtime_recovery_deadline(report, error or report.get("error", "同阶段恢复"))
                elif destination is not None:
                    returned.append(destination)
        # 落盘有独立期限。只有原本就在恢复的轮次才由写入方同时复查导航期限。
        if state not in {"ready", "entry_notice_closed", "search_cancel_confirmed", "waiting_persistence"}:
            self.check_runtime_recovery_deadline(report, error or report.get("error", "普通恢复"))
        previous = report.setdefault("runtime_recovery", {})
        detail = str(error) if error is not None else None
        now = time.monotonic()
        if previous.get("state") == state and previous.get("detail") == detail:
            if now >= previous.get("next_log", 0) and state in {"waiting_connection", "waiting_page", "waiting_room", "waiting_login"}:
                self.safe_log(f"协力仍在复查，{detail or '等待安全页面'}，未增加演出次数")
                previous["next_log"] = now + 15
            return
        previous.update(state=state, detail=detail, next_log=now + 15)
        report["task_state"] = state
        if error is not None:
            previous["error"] = f"{type(error).__name__}: {error}"
        # 相同等待状态不刷日志和磁盘；恢复、释放及持久化证据分别记录。
        labels = {"waiting_release": "等待触点释放确认", "waiting_connection": "等待连接恢复",
                  "waiting_page": "等待安全页面", "waiting_room": "等待房间安全恢复",
                  "waiting_persistence": "等待结果文件可写", "waiting_resource": "正在复查体力和回复提示",
                  "waiting_login": "等待结算后标题登录或用户返回主页",
                  "waiting_entry_notice": "等待入口公告关闭", "entry_notice_closed": "入口公告已确认关闭",
                  "waiting_room_search": "等待入房前搜索取消", "search_cancel_confirmed": "入房前搜索已确认取消",
                  "ready": "已恢复准备"}
        try:
            if enabled():
                _write_json(directory / "report.json", report)
        except OSError as persistence_error:
            report["persistence_error"] = str(persistence_error)
        self.safe_log(f"协力恢复：{labels.get(state, '等待恢复')}；{detail or '保留当前状态'}；本局未增加完成次数")

    def close_pending_player(self, player, report, directory, *, cancelled=False):
        self.pending_native_player = player
        while True:
            try:
                player.close()
            except Exception as error:
                report["release_error"] = f"{type(error).__name__}: {error}"
            report["playback"] = player.report
            if release_finished(report):
                self.pending_native_player = None
                report.get("operation_waits", {}).pop("release", None)
                return
            if cancelled:
                return
            self.recovery_state(report, directory, "waiting_release")
            self.check_runtime_stop()
            self.pause(1.)

    def recover_runtime_failure(self, report, directory, error):
        self.current_report = self.last_report = report
        try:
            # 先建立预算，截止时仍须给这轮新帧一次确认真实目的页或房内进展的机会。
            self.check_runtime_recovery_deadline(report, error, enforce=False)
            while True:
                try:
                    if report.get("death_confirmed"):
                        # 死亡已经确证，二次清理或落盘异常只能等待终止，不能恢复新局。
                        self.finish_death(report, directory)
                        self.persist_runtime_report(report, directory)
                        raise LifeDepleted("恢复等待中确认演出死亡，触点释放后结束协力整批")
                    return self.wait_runtime_destination(report, directory, error)
                except (InterruptedError, LifeDepleted, RuntimeRecoveryExhausted):
                    raise
                except Exception as recovery_error:
                    self.check_entry_recovery_deadline(report, error)
                    self.check_runtime_recovery_deadline(report, error)
                    state = "waiting_connection" if isinstance(recovery_error, OSError) else "waiting_page"
                    self.recovery_state(report, directory, state, recovery_error)
                    self.check_runtime_stop()
                    self.pause(2.)
        except RuntimeRecoveryExhausted:
            self.persist_recovery_terminal_report(report, directory)
            raise
        except InterruptedError:
            # 截图、恢复或退避中的新停止都经过同一审计出口；保留原失败原因。
            report["cancelled"] = True
            report["stopped_at"] = datetime.now().astimezone().isoformat()
            try:
                if enabled():
                    _write_json(directory / "report.json", report)
            except (OSError, ValueError):
                pass
            raise

    def settlement_completion_candidate(self, report):
        end = report.get("end_detection", {})
        return (report.get("phase") == "settlement" and input_finished(report)
                and not report.get("death_confirmed") and not report.get("cancelled")
                and end.get("method") == "cooperative_settlement_confirmed"
                and end.get("confirmation_frames", 0) >= 2
                and end.get("input_and_release_complete") is True
                and end.get("settlement_page") in {"team_result", "personal_result"})

    def reconcile_bonus_recovery(self, frame, report, directory):
        # OK 已发出但回执、画面或体力数值可能迟到。只复核已请求的这一批，不重新打开用药窗口。
        batch = report.get("recovery", {})
        if (not self.waiting_for_bonus(report) or not batch.get("ok_requested")
                or batch.get("status") not in {"started", "credited"}
                or report.get("joined_room") or report.get("skipped_after_input")
                or report.get("phase") in {"playing", "settlement"} or not self.recovery_hud_absent(frame)):
            return False
        before = batch.get("available_before")
        count = batch.get("requested_bottles")
        expected = batch.get("expected_increase")
        if (type(before) is not int or before < 0 or type(count) is not int or count < 1
                or batch.get("mode") not in {"small", "large"}
                or expected != count * (10 if batch["mode"] == "large" else 1)
                or not self.navigator._bonus_return_visible(frame)):
            return False
        value, _ = self.read_available_bonus(frame)
        if value < before + expected:
            return False
        self.pause(.3)
        fresh = self.device.screenshot()
        self.check_runtime_stop()
        if (not self.recovery_hud_absent(fresh) or not self.navigator._bonus_return_visible(fresh)
                or self.read_available_bonus(fresh)[0] != value):
            return False
        batch.update(status="credited", completed_bottles=count, available_after=value, confirmed_frames=2)
        self.navigator.recovery_evidence = dict(batch)
        self.navigator._persist_recovery_evidence()
        _write_json(directory / "report.json", report)
        if self.navigator.bonus_notice_amount(fresh) == expected:
            self.navigator.close_room_bonus_notice(
                expected, "关闭已核实到账的体力回复提示",
                check_wait=lambda: self.check_runtime_recovery_deadline(report, "等待关闭体力提示"))
        report["bonus"].update(availability="recovered", available_after=value)
        self.safe_log(f"已复核体力从 {before} 变为 {value}，保留本批 {count} 瓶记录，继续当前局")
        return True

    def wait_runtime_destination(self, report, directory, error):
        # 诊断禁写时路径对外为空，恢复事件仍须独立存在；目录只作内存标识，不要求落盘。
        run_id = report.get("run_id")
        episode_key = ("run", str(run_id)) if run_id else ("directory", str(directory.absolute()))
        safe_backs = report.get("runtime_recovery", {}).get("safe_backs", 0)
        last_death_sample = float("-inf")
        title_streak = 0
        while True:
            self.check_runtime_stop()
            if self.entry_notice_scope(report):
                self.entry_notice_state(report).setdefault(
                    "recovery_deadline", time.monotonic() + ENTRY_RECOVERY_WAIT_SECONDS)
            if (getattr(self, "pending_native_player", None) is not None
                    or report.get("playback") is not None and not release_finished(report)):
                # 连接恢复、主页截图或新的 Native 进程都不能替代上一轮 reset 的释放证明。
                title_streak = 0
                self.recovery_state(report, directory, "waiting_release", error)
                self.pause(1.)
                continue
            captured_at = time.monotonic()
            try:
                frame = self.device.screenshot()
            except Exception as connection_error:
                self.check_entry_recovery_deadline(report, error)
                title_streak = 0
                self.recovery_state(report, directory, "waiting_connection", connection_error)
                self.pause(1.)
                continue
            # 截止这轮的新帧可能已进入房内或演奏；先撤销入口权限，再决定能否有限终止。
            if self.handle_entry_restriction(frame, report, directory):
                self.check_entry_recovery_deadline(report, error)
                self.check_runtime_recovery_deadline(report, error)
                continue
            if self.handle_previous_bonus_notice(frame, report):
                self.check_entry_recovery_deadline(report, error)
                self.check_runtime_recovery_deadline(report, error)
                continue
            if self.reconcile_bonus_recovery(frame, report, directory):
                continue
            self.observe_entry_scope(frame, report)
            self.check_entry_recovery_deadline(report, error)
            if self.handle_entry_notice(frame, report, directory):
                continue
            if self.handle_room_search(frame, report, directory):
                # 取消回执不证明完成；确认双帧房间选择后才可沿原任务重新准备。
                if report.get("room_search_recovery", {}).get("search_cancel_confirmed"):
                    frame = self.device.screenshot()
                else:
                    continue
            if (report.get("skipped_after_input") or report.get("joined_room")
                    or report.get("ready_confirmed")) and time.monotonic() - last_death_sample >= PLAY_OBSERVATION_INTERVAL:
                last_death_sample = time.monotonic()
                if self.observe_recovery_death(frame, directory, captured_at=captured_at):
                    report["death_confirmed"] = True
                    report["death_confirmed_at"] = datetime.now().astimezone().isoformat()
                    self.finish_death(report, directory)
                    self.persist_runtime_report(report, directory)
                    raise LifeDepleted("恢复等待中确认演出死亡，触点释放后结束协力整批")
            eligible_login = (report.get("phase") == "settlement" and input_finished(report)
                              and not report.get("death_confirmed"))
            title_only = (not blank_transition(frame) and self.recovery_hud_absent(frame)
                          and self.score(frame, "title_screen") >= self.navigator.threshold
                          and all(self.score(frame, page) < self.navigator.threshold
                                  for page in PAGE_AREAS if page != "title_screen"))
            title_streak = title_streak + 1 if eligible_login and title_only else 0
            login = getattr(self, "settlement_login", None)
            login_active = login is not None and not getattr(self, "settlement_login_completed", False)
            if eligible_login and (login_active or title_streak >= 2):
                factory = getattr(self, "settlement_login_factory", None)
                source_report = str(directory / "report.json") if enabled() else None
                same_episode = episode_key in getattr(self, "settlement_login_episodes", set())
                if factory is not None and (login_active or not same_episode):
                    if not login_active:
                        # 启动登录的期限已经结束；本次结算独立建服务，普通恢复沿袭同一实例。
                        self.settlement_login = login = factory()
                        self.settlement_login_budget_deadline = time.monotonic() + 60
                        self.settlement_login_source = source_report
                        self.settlement_login_episodes = set()
                        self.settlement_login_completed = False
                    # 未完成服务跨报告沿袭预算；新报告也归入同一事件，完成后不能再开登录期限。
                    self.settlement_login_episodes.add(episode_key)
                    report["settlement_login"] = {"source_report": self.settlement_login_source,
                                                  "status": "waiting"}
                    self.recovery_state(report, directory, "waiting_login", error)
                    self.check_runtime_stop()
                    try:
                        outcome = login.run(wait_for_home=True, resume=True)
                    except InterruptedError:
                        raise
                    except Exception as login_error:
                        report["settlement_login"].update(error=f"{type(login_error).__name__}: {login_error}",
                                                          report=getattr(login, "report", {}))
                        self.recovery_state(report, directory, "waiting_login", login_error)
                        self.pause(PLAY_OBSERVATION_INTERVAL)
                        continue
                    self.settlement_login_completed = True
                    report["settlement_login"].update(status="home_confirmed", report=outcome)
                    # 登录回执不等于本局完成，下一张安全主页和 preflight 才能确认返回。
                    title_streak = 0
                    continue
            if not blank_transition(frame):
                hud_absent = self.recovery_hud_absent(frame)
                attempt = (report["attempts"][-1] if report.get("attempts") else report.setdefault("runtime_attempt", {}))
                matching_recovery = attempt.get("room_recovery", {})
                no_input = (report.get("playback") or {}).get("sent_actions", 0) == 0
                if (not getattr(self, "room_progress", None) and attempt.get("member_wait_deadline") is not None
                        and self.room_stage(frame) == "matching"):
                    self.room_progress = {"stage": "matching", "deadline": attempt["member_wait_deadline"]}
                stage = self.observe_room_progress(frame, enforce=False) if hud_absent and no_input else None
                progress = getattr(self, "room_progress", {})
                if stage is not None:
                    # ACK 失败也可能已实际进房，唯一房内新帧才补记入房证明并沿袭该房计时。
                    self.matched = True
                    report["joined_room"] = True
                    attempt.setdefault("join_confirmed_at", captured_at)
                    attempt.setdefault("join_confirmed_page", "cooperative_" + stage)
                    self.join_deadline = None
                    if stage == "matching":
                        attempt.setdefault("member_wait_deadline", progress["deadline"])
                    if time.monotonic() >= progress["deadline"]:
                        if (matching_recovery.get("exit_requests", matching_recovery.get("exit_clicks", 0)) >= 3
                                or time.monotonic() >= matching_recovery.get("exit_deadline", float("inf"))):
                            if getattr(self, "room_search_guard", False):
                                self.runtime_terminal(report, "房内 ESC 恢复的三次请求或 20 秒期限已耗尽，已停止任务")
                            self.recovery_state(report, directory, "waiting_room", "房内 ESC 请求或 20 秒期限已耗尽，等待安全返回")
                            self.pause(2.)
                            continue
                        destination = self.return_after_room_timeout(attempt, directory)
                        if destination is not None:
                            frame, stage = destination
                            self.resume_stage = stage
                            self.resume_selection = stage == "select"
                            self.entry_deadline = None
                            self.device.preflight()
                            self.recovery_state(report, directory, "ready", destination=stage)
                            return
                        frame = self.device.screenshot()
                        hud_absent = self.recovery_hud_absent(frame) and not blank_transition(frame)
                    elif stage not in MATCHING_STAGES:
                        self.resume_stage = stage
                        self.resume_selection = stage == "select"
                        self.entry_deadline = None
                        self.device.preflight()
                        self.recovery_state(report, directory, "ready", destination=stage)
                        return
                    else:
                        self.recovery_state(report, directory, "waiting_room", "仍在原房间 180 秒无进展等待期内，不提前退房")
                        self.pause(2.)
                        continue
                if hud_absent and self.clear_navigation_overlay(frame) and (self.room_destination(frame)
                        or any(self.score(frame, page) >= self.navigator.threshold for page in ("home", "live_menu"))):
                    if (self.settlement_completion_candidate(report)
                            and self.score(frame, "home") >= self.navigator.threshold
                            and all(self.score(frame, page) < self.navigator.threshold
                                    for page in (set(PAGE_AREAS) - {"home"}) | {"live_menu", "song_select", "prepare", "recovery_dialog"})):
                        # 原结算的双帧证据与本轮执行证明仍成立，恢复后只补确认主页，不重演或扣重匹配。
                        self.device.preflight()
                        self.check_runtime_stop()
                        report.update(returned_home=True, performance_completed=True,
                                      completed=report.get("judgements", {}).get("total_matches_chart") is True)
                        report["settlement_recovered"] = True
                        if not report["completed"]:
                            report.setdefault("settlement_warning", "个人判定未完整读取或音数未匹配，保留实际数据并继续下一曲")
                        self.recovery_state(report, directory, "ready", destination="settlement_home")
                        return
                    if self.room_destination(frame):
                        self.entry_deadline = None
                        self.entry_notice_disqualified = True
                        if (getattr(self, "join_deadline", None) is not None
                                and time.monotonic() >= self.join_deadline):
                            self.recovery_state(report, directory, "waiting_room", "入房确认 60 秒已耗尽，未见实际房内页，不重复加入")
                            self.pause(2.)
                            continue
                    expired = (getattr(self, "entry_deadline", None) is not None and time.monotonic() >= self.entry_deadline
                               and self.score(frame, "cooperative_room") < self.navigator.threshold)
                    if expired and self.entry_navigation_scope(report):
                        # 旧入口超时后，迟到的明确主页仍可在原恢复期限内推进，不能只记录等待。
                        self.entry_navigation = getattr(self, "entry_navigation", {})
                        report["entry_navigation"] = self.entry_navigation
                        self.advance_live_entry(frame, report)
                        self.pause(1.)
                        continue
                    if expired:
                        self.recovery_state(report, directory, "waiting_page", error)
                        self.pause(2.)
                        continue
                    bonus = report.get("bonus", {})
                    recovery = report.get("recovery", {})
                    if bonus.get("availability") == "insufficient" or recovery.get("status") == "started":
                        try:
                            if recovery.get("status") == "started" and recovery.get("ok_requested"):
                                raise ValueError("已请求体力回复，继续双帧复查整批到账，不重复用药")
                            available, _ = self.read_available_bonus(frame)
                            consumption = bonus.get("consumption")
                            if (type(consumption) is int and type(available) is int
                                    and 0 <= available < consumption <= 10):
                                report.pop("runtime_resource_ready", None)
                            if type(consumption) is not int or available < consumption:
                                raise ValueError("体力尚未足额确认，继续复查，不追加另一批饮料")
                            report["runtime_resource_ready"] = True
                        except ValueError as resource_error:
                            self.recovery_state(report, directory, "waiting_resource", resource_error)
                            self.pause(1.)
                            continue
                    # 环境仍不合格时留在同一恢复等待，避免不断创建失败报告。
                    self.device.preflight()
                    if report.get("joined_room") and not report.get("rematch_number"):
                        self.round_rematches = getattr(self, "round_rematches", 0) + 1
                        report["rematch_number"] = self.round_rematches
                        self.resume_selection, self.resume_stage = False, None
                        self.room_progress = {}
                    if getattr(self, "recovery_sample_frames", None):
                        self.persist_runtime_report(report, directory)
                    self.recovery_state(report, directory, "ready", destination=("room" if self.room_destination(frame)
                                        else "home" if self.score(frame, "home") >= self.navigator.threshold else "live_menu"))
                    return
                # 结算必须有明确正向标签；标题、开场、加载、未知页和演奏页不能盲按 BACK。
                settlement = self.settlement_page(frame)
                if safe_backs < 3 and hud_absent and settlement in {"team_result", "personal_result"}:
                    self.pause(PLAY_OBSERVATION_INTERVAL)
                    confirmation = self.device.screenshot()
                    if (not blank_transition(confirmation) and self.recovery_hud_absent(confirmation)
                            and self.settlement_page(confirmation) == settlement):
                        self.check_runtime_stop()
                        safe_backs += 1
                        report.setdefault("runtime_recovery", {})["safe_backs"] = safe_backs
                        self.device.back()
                        self.pause(1.)
                        continue
            self.recovery_state(report, directory, "waiting_page", error)
            self.pause(2.)

    def clear_navigation_overlay(self, frame):
        return all(self.score(frame, page) < self.navigator.threshold
                   for page in ("cooperative_disbanded", "cooperative_disbanded_dialog"))

    def room_destination(self, frame):
        return (not blank_transition(frame) and self.recovery_hud_absent(frame)
                and self.score(frame, "cooperative_room") >= self.navigator.threshold
                and self.clear_navigation_overlay(frame) and not self.room_search_visible(frame))

    def recovery_hud_absent(self, frame):
        return (self.score(frame, "playing") < self.navigator.threshold
                and self.navigator.match(frame, "life_hud", LIFE_HUD_AREA)[0] < self.navigator.threshold)

    def make_report_directory(self, directory):
        wait = {}
        while True:
            self.check_runtime_stop()
            try:
                make_directory(directory, parents=True, exist_ok=True)
                return
            except OSError as error:
                # 日志目录不可写时保留同一目录重试，不开始任何设备或页面操作。
                self.check_operation_wait(wait, "directory", "创建本局报告目录", error)
                self.pause(1.)

    def observe_recovery_death(self, frame, directory, *, captured_at=None):
        captured_at = time.monotonic() if captured_at is None else captured_at
        if captured_at - self.life_guard.last_sample_at < PLAY_OBSERVATION_INTERVAL:
            return False
        self.life_guard.last_sample_at = captured_at
        if not hasattr(self, "recovery_sample_frames"):
            self.recovery_sample_frames = deque(maxlen=8)
        sample = {"captured_at": captured_at, "playfield_visible": False, "bar_observed": False, "zero_method": "not_read", "zero_template_score": None,
                  "zero_value": None, "death_class": None}
        depleted = False
        life_observed = False
        try:
            try:
                visible = self.observe_cooperative_playfield(frame, directory)
                sample["playfield_visible"] = visible
            except CooperativePlaybackInterrupted:
                monitor = self.last_report.get("playfield_monitor", {})
                depleted = monitor.get("abnormal_page") == "live_failed" and monitor.get("confirmation_frames", 0) >= 2
                sample["death_class"] = "live_failed" if depleted else None
                return depleted
            if not visible:
                return False
            def read_zero(image):
                template = getattr(self.navigator, "zero_life_template", None)
                if isinstance(template, ZeroLifeTemplate):
                    sample["zero_method"] = "template"
                    sample["zero_template_score"] = template.score(image, (1090, 16, 1187, 45))
                    return sample["zero_template_score"] >= .90
                sample["zero_method"] = "ocr"
                try:
                    sample["zero_value"] = self.read_optional_number(image, (1090, 16, 1187, 45))
                    return sample["zero_value"] == 0
                except ValueError:
                    return False
            life_observed = True
            sample["bar_observed"] = True
            depleted = self.life_guard.observe(frame, read_zero)
            sample["death_class"] = "life_zero" if depleted else None
            return depleted
        finally:
            monitor = self.last_report.get("playfield_monitor", {})
            sample.update(pause_score=monitor.get("pause_score"), life_hud_score=monitor.get("life_hud_score"),
                          filled_pixels=self.life_guard.bar_fill_pixels if life_observed else None,
                          total_pixels=self.life_guard.bar_total_pixels if life_observed else None,
                          zero_streak=self.life_guard.zero_streak, death_confirmed=depleted,
                          abnormal_page=monitor.get("abnormal_page"), confirmation_frames=monitor.get("confirmation_frames"))
            # 复用原两秒观察帧并固定内存容量；只在已经清理后保存，不追加设备采样。
            sample["blank_transition"] = bool(blank_transition(frame))
            if sample["blank_transition"]:
                # 转场没有可用页面分数；不能把上一帧 FAILED 或 HUD 证据贴到本帧。
                sample.update(pause_score=None, life_hud_score=None, abnormal_page=None, confirmation_frames=0)
            self.recovery_observation_count = getattr(self, "recovery_observation_count", 0) + 1
            self.recovery_sample_frames.append((sample, frame))
            self.last_report["recovery_observation"] = {"capacity": 8, "capture_clock": "request_start_monotonic",
                                                       "sample_interval_s": PLAY_OBSERVATION_INTERVAL,
                                                       "total_observations": self.recovery_observation_count,
                                                       "truncated": self.recovery_observation_count > 8,
                                                       "samples": [item[0] for item in self.recovery_sample_frames]}
            self.last_report["life_monitor"] = {"samples": self.life_guard.samples,
                                                "zero_confirmed": self.life_guard.zero_confirmed,
                                                "zero_streak": self.life_guard.zero_streak}

    def wait_death_release(self, report, directory):
        while report.get("playback") is not None and not release_finished(report):
            self.recovery_state(report, directory, "waiting_release")
            self.check_runtime_stop()
            self.pause(1.)

    def finish_death(self, report, directory):
        self.record_retry_death(report)
        self.wait_death_release(report, directory)
        budget = getattr(self, 'failure_retry_budget', None)
        if budget is not None:
            budget.publish()
        while True:
            self.check_runtime_stop()
            try:
                self.background_game(report, directory, "life_zero")
                return
            except InterruptedError:
                raise
            except Exception as error:
                self.check_operation_wait(report, "home", "死亡后返回模拟器主页", error)
                self.recovery_state(report, directory, "waiting_connection", error)
                self.pause(2.)

    def record_retry_death(self, report):
        budget = getattr(self, 'failure_retry_budget', None)
        if budget is not None:
            budget.record_failure(self._failure_retry_event_id, publish=False)
            if release_finished(report):
                budget.publish()
            report['failure_retry'] = budget.snapshot()

    def restart_after_death(self, report, directory):
        self.check_runtime_stop()
        if (not release_finished(report) or getattr(self, 'pending_native_player', None) is not None
                or report.get('background_exit', {}).get('confirmed') is not True):
            raise RuntimeError('协力死亡尚无当前释放及模拟器主页证明，禁止重启游戏')
        restart = report.setdefault('failure_retry_restart', {})
        self.device.checked_shell('am force-stop com.sega.pjsekai')
        restart['force_stop_completed'] = True
        self.check_runtime_stop()
        stopped = self.device.checked_shell('if pidof com.sega.pjsekai >/dev/null 2>&1; then echo MAAPJSK_RUNNING; else probe_status=$?; if [ "$probe_status" -eq 1 ]; then echo MAAPJSK_STOPPED; else echo MAAPJSK_PROBE_FAILED; fi; fi')
        if stopped.strip() != 'MAAPJSK_STOPPED':
            raise RuntimeError('日服游戏进程未明确关闭，禁止重新启动')
        restart['process_stopped_confirmed'] = True
        self.check_runtime_stop()
        def launch_game():
            self.check_runtime_stop()
            self.device.checked_shell('monkey -p com.sega.pjsekai -c android.intent.category.LAUNCHER 1')
            self.check_runtime_stop()
        login = GameLogin(self.device, self.navigator, self.report_root.parent / 'game-login-runs',
                          stop_requested=self.stop_requested, log_message=self.safe_log,
                          ocr=getattr(self, 'ocr', None), launch_game=launch_game)
        restart['login'] = login.run(wait_for_home=True)
        self.check_runtime_stop()
        if restart['login'].get('completed') is not True or restart['login'].get('phase') != 'home_confirmed':
            raise RuntimeError('协力重启登录尚未确认游戏主页，停止重试')

    def retry_dead_performance(self, report, directory):
        self.check_runtime_stop()
        budget = self.failure_retry_budget
        self.record_retry_death(report)
        if (report.get('cancelled') or not release_finished(report)
                or getattr(self, 'pending_native_player', None) is not None
                or report.get('background_exit', {}).get('confirmed') is not True
                or not budget.reserve_retry(self._failure_retry_event_id)):
            return False
        report['failure_retry'] = budget.snapshot()
        self.persist_runtime_report(report, directory)
        self.safe_log('协力本局失败，已返回模拟器主页；准备按剩余重试次数重启并继续')
        try:
            self.check_runtime_stop()
            self.restart_after_death(report, directory)
        except Exception as error:
            report['failure_retry_restart_error'] = f'{type(error).__name__}: {error}'
            self.persist_runtime_report(report, directory)
            raise
        self.persist_runtime_report(report, directory)
        self.round_rematches = self.entry_request_count = self.menu_request_count = self.join_request_count = 0
        self.entry_navigation = {}
        self.entry_deadline = self.join_deadline = None
        self.resume_selection, self.resume_stage, self.matched = False, None, False
        self.room_progress = {}
        self.entry_notice_recovery = {"requests": 0, "closed": False}
        self.entry_notice_disqualified = False
        self.room_search_recovery = None
        self.runtime_recovery_episode = None
        self.safe_log(f'协力真实死亡后已重启登录；累计失败 {budget.failure_count} 次，'
                      f'重试 {budget.retries_used}/{budget.limit}，继续剩余演出')
        return True

    def save_recovery_evidence(self, report, directory):
        if report.get("playback") is not None and not release_finished(report):
            return
        frames = getattr(self, "recovery_sample_frames", ())
        for index, (sample, frame) in enumerate(frames):
            name = f"recovery-sample-{index:02d}.png"
            write_image(directory / name, frame)
            sample["path"] = name
        if frames:
            report["recovery_observation"]["samples"] = [sample for sample, _ in frames]

    def persist_runtime_report(self, report, directory):
        if report.get("entry_restriction") or report.get("runtime_recovery_error") or report.get("entry_recovery_error"):
            self.persist_recovery_terminal_report(report, directory)
            return
        if not enabled():
            report["persistence_confirmed"] = False
            report["task_state"] = "completed_in_memory" if report.get("completed") else "observed_in_memory"
            report["diagnostics_disabled"] = True
            return
        evidence_saved = False
        completion_candidate = report.get("completed", False)
        while True:
            try:
                if not evidence_saved:
                    self.save_evidence(report, self.current_directory)
                    evidence_saved = True
                report["completed"] = completion_candidate
                _write_json(directory / "report.json", report)
                append_cooperative_result_index(self.report_root, directory, report)
                report["persistence_confirmed"] = True
                report["task_state"] = "recorded"
                if report.get("runtime_recovery", {}).get("state") == "waiting_persistence":
                    report["runtime_recovery"]["state"] = "persisted"
                _write_json(directory / "report.json", report)
                report.get("operation_waits", {}).pop("persistence", None)
                return
            except (MemoryError, cv2.error) as error:
                # 图片编码也可能耗尽内存。只补存数值报告，不再进入截图和编码路径。
                try:
                    self.check_memory_failure(report, error)
                except RuntimeRecoveryExhausted:
                    self.persist_recovery_terminal_report(report, directory)
                    raise
                raise
            except (OSError, UnicodeError, csv.Error, ValueError) as error:
                report["completed"] = False
                report["persistence_confirmed"] = False
                report["persistence_error"] = f"{type(error).__name__}: {error}"
                if report.get("cancelled"):
                    return
                try:
                    if report.get("error"):
                        self.check_entry_recovery_deadline(report, error)
                        self.check_runtime_recovery_deadline(report, error)
                    self.check_operation_wait(report, "persistence", "写入协力报告或成绩", error,
                                              seconds=RUNTIME_RECOVERY_WAIT_SECONDS)
                except RuntimeRecoveryExhausted:
                    self.persist_recovery_terminal_report(report, directory)
                    raise
                self.recovery_state(report, directory, "waiting_persistence", error)
                self.check_runtime_stop()
                self.pause(1.)

    def persist_entry_terminal_report(self, report, directory):
        return self.persist_recovery_terminal_report(report, directory)

    def persist_recovery_terminal_report(self, report, directory):
        # 此处没有完成输入或计数可保护；终态写入失败只能明确告知，不能再次永久等待。
        report.update(completed=False, task_state=("entry_restricted" if report.get("entry_restriction") else "entry_recovery_exhausted" if report.get("entry_recovery_error")
                                                   else "runtime_recovery_exhausted"), persistence_confirmed=False)
        if not enabled():
            report["diagnostics_disabled"] = True
            return
        for action in (lambda: _write_json(directory / "report.json", report),
                       lambda: append_cooperative_result_index(self.report_root, directory, report)):
            try:
                action()
            except (OSError, UnicodeError, csv.Error, ValueError, KeyError, TypeError, MemoryError) as persistence_error:
                report["persistence_error"] = f"{type(persistence_error).__name__}: {persistence_error}"
                self.safe_log(f"协力恢复已停止；原始错误保留在内存，报告未能完整保存：{persistence_error}")

    def room_stage(self, frame):
        if blank_transition(frame) or not self.recovery_hud_absent(frame):
            return None
        if any(self.score(frame, page) >= self.navigator.threshold for page in
               ("cooperative_disbanded", "cooperative_disbanded_dialog")):
            return None
        pages = {"matching": "cooperative_matching", "select": "cooperative_select",
                 "shuffle": "cooperative_shuffle", "ready": "cooperative_ready", "cancel": "cooperative_cancel"}
        observed = [stage for stage, page in pages.items() if page in self.navigator.templates
                    and self.score(frame, page) >= (max(.90, self.navigator.threshold) if stage == "shuffle" else self.navigator.threshold)]
        if self.five_vs_five is not None:
            # 两种公房共用准备页。没有本任务的入房请求，或出现普通协力投票页时，不接管现有房间。
            if not self.join_request_count or any(stage in {"matching", "select", "shuffle"} for stage in observed):
                return None
            stage = self.five_vs_five.matching_stage(frame)
            if stage is not None:
                observed.append(stage)
        return observed[0] if len(observed) == 1 else None

    def observe_room_progress(self, frame, *, enforce=True):
        stage = self.room_stage(frame)
        progress = getattr(self, "room_progress", None)
        if progress is None:
            progress = self.room_progress = {}
        if stage is not None and (not progress or ROOM_STAGE_RANK[stage] > ROOM_STAGE_RANK.get(progress.get("stage"), -1)):
            progress.update(stage=stage, observed_at=time.monotonic(), deadline=time.monotonic() + ROOM_WAIT_SECONDS)
        report = getattr(self, "current_report", None)
        if isinstance(report, dict):
            report["room_progress"] = progress
        if enforce and progress and time.monotonic() >= progress["deadline"]:
            raise RoomIdleTimeout(f"房内 {progress['stage']} 连续 180 秒无后续，清理后尝试 ESC 返回")
        return stage

    def wait_room_stage(self, target_stages, *, first_frame=None):
        frame = first_frame
        initial_deadline = time.monotonic() + ROOM_WAIT_SECONDS
        notice = time.monotonic() + 30
        while True:
            self.check_runtime_stop()
            if frame is None:
                frame = self.screenshot()
            self.guard_room(frame)
            stage = self.observe_room_progress(frame)
            if stage in target_stages:
                return frame, stage
            if not self.recovery_hud_absent(frame):
                raise RuntimeError("房内等待已出现演奏 HUD，拒绝从歌曲中途开始")
            if not self.room_progress and time.monotonic() >= initial_deadline:
                raise TimeoutError("房内连续 180 秒未确认初始阶段，复查安全页面")
            if time.monotonic() >= notice:
                self.safe_log(f"仍在等待房间推进，当前阶段 {stage or '待确认'}，连续 180 秒无进展将复查")
                notice = time.monotonic() + 30
            self.pause(.15)
            frame = None

    def return_after_room_timeout(self, attempt, directory):
        current = self.current_report or {}
        playback = current.get("playback") or {}
        if playback.get("sent_actions", 0) or (playback and not release_finished(current)):
            raise RuntimeError("已有谱面输入或当前触点释放未确认，禁止 ESC 退房")
        recovery = attempt.setdefault("room_recovery", {})
        recovery.setdefault("exit_requests", recovery.get("exit_clicks", 0))
        recovery.setdefault("exit_deadline", time.monotonic() + 20)
        recovery.update(reason="room_idle_timeout", exit_method="android_back", exit_limit=3)
        rank = ROOM_STAGE_RANK
        original = getattr(self, "room_progress", {}).get("stage")
        while time.monotonic() < recovery["exit_deadline"]:
            self.check_runtime_stop()
            frame = self.screenshot()
            if self.room_destination(frame):
                recovery["returned_to_room"] = True
                return None
            stage = self.observe_room_progress(frame, enforce=False)
            if stage is not None and original is not None and rank[stage] > rank[original]:
                recovery["progress_arrived"] = stage
                return frame, stage
            if stage is not None and recovery["exit_requests"] < 3:
                write_image(directory / "room-idle-before-exit.png", frame)
                self.safe_log(f"房内等待超时：ESC 请求 {recovery['exit_requests'] + 1}/3")
                frame = self.screenshot()
                self.check_runtime_stop()
                if time.monotonic() >= recovery["exit_deadline"]:
                    break
                if self.room_destination(frame):
                    recovery["returned_to_room"] = True
                    return None
                stage = self.observe_room_progress(frame, enforce=False)
                if stage is not None and original is not None and rank[stage] > rank[original]:
                    recovery["progress_arrived"] = stage
                    return frame, stage
                if stage is not None:
                    recovery["exit_requests"] += 1
                    self.device.back()
                    self.pause(1.)
                    continue
            self.pause(.15)
        if getattr(self, "room_search_guard", False):
            # 最后再取一张真实画面，截止帧的安全返回或严格正向进展优先于终态。
            frame = self.screenshot()
            if self.room_destination(frame):
                recovery["returned_to_room"] = True
                return None
            stage = self.observe_room_progress(frame, enforce=False)
            if stage is not None and original is not None and rank[stage] > rank[original]:
                recovery["progress_arrived"] = stage
                return frame, stage
            self.runtime_terminal(current, "房内 ESC 恢复的 20 秒／三次请求已耗尽，已停止任务")
        raise TimeoutError("房内 ESC 恢复的 20 秒／三次请求已耗尽，等待安全页面或用户处理")

    def confirm_room_join(self, attempt):
        if getattr(self, "join_deadline", None) is None:
            self.join_deadline = time.monotonic() + ENTRY_WAIT_SECONDS
        attempt.setdefault("join_deadline", self.join_deadline)
        while time.monotonic() < self.join_deadline:
            self.check_runtime_stop()
            frame = self.screenshot()
            self.guard_room(frame)
            if self.room_search_visible(frame):
                attempt["entry_search_observed"] = True
                attempt.setdefault("entry_search_observed_at", time.monotonic())
                current = self.current_report
                if current is not None:
                    self.room_search_state(current).setdefault("observed_at", time.monotonic())
            stage = self.room_stage(frame)
            if stage is not None:
                page = "cooperative_" + stage
                attempt["join_confirmed_at"] = time.monotonic()
                attempt["join_confirmed_page"] = page
                self.join_deadline = None
                self.matched = True
                self.observe_room_progress(frame)
                if stage == "matching":
                    attempt.setdefault("member_wait_deadline", self.room_progress["deadline"])
                return frame, page
            self.pause(.15)
        raise TimeoutError("点击房间后 60 秒未确认实际入房，保留本局等待安全恢复")

    def tap_preparation(self, point, reason, report):
        # 倒计时不会等设备回执，回执丢失也可能已切页。保留错误，读下一张新帧，绝不原位补点取消。
        self.check_runtime_stop()
        try:
            self.navigator.tap(*point, reason)
        except InterruptedError:
            raise
        except (OSError, RuntimeError) as error:
            self.check_runtime_stop()
            report.setdefault("preparation_input_errors", []).append({"action": reason, "error": str(error)})

    def request_difficulty(self, difficulty, report):
        point = (FIVE_VS_FIVE_POINTS[difficulty] if self.five_vs_five is not None
                 else COOPERATIVE_DIFFICULTIES[difficulty][0])
        self.tap_preparation(point, f"选择 {difficulty.upper()} 难度", report)
        report["difficulty_requested"] = True

    def choose(self, room, difficulty, song_mode, report, directory, *, on_matching=None):
        attempt = report["attempts"][-1] if report.get("attempts") else report.setdefault("runtime_attempt", {})
        if getattr(self, "resume_selection", False) or getattr(self, "resume_stage", None):
            frame = self.screenshot()
            self.guard_room(frame)
            stage = self.observe_room_progress(frame)
            if stage is None:
                if (getattr(self, "resume_stage", None) in {"ready", "cancel"}
                        and getattr(self, "join_request_count", 0) > 0
                        and self.room_progress.get("stage") in {"ready", "cancel"}):
                    self.matched = True
                    self.resume_selection = False
                    self.resume_stage = None
                    report["ready_auto_advanced"] = True
                    return None, frame
                raise RuntimeError("原房间恢复页面未确认，保留沿袭，不重新入房")
            if getattr(self, "resume_stage", None) == "cancel" and stage != "cancel":
                raise RuntimeError("已准备房间的当前状态未确认，禁止重复投票或准备")
        else:
            self.matched = False
            self.wait_page("cooperative_room", ENTRY_WAIT_SECONDS, guard=False)
            if getattr(self, "join_deadline", None) is not None and time.monotonic() >= self.join_deadline:
                raise TimeoutError("同次入房确认 60 秒已耗尽，不重复加入")
            if getattr(self, "join_deadline", None) is None:
                self.join_deadline = time.monotonic() + ENTRY_WAIT_SECONDS
            attempt.setdefault("join_deadline", self.join_deadline)
            self.join_request_count = getattr(self, "join_request_count", 0) + 1
            self.room_search_recovery = None
            self.room_progress = {}
            self.tap_page("cooperative_room", 920, 245 if room == "free" else 431,
                          "匹配自由房间" if room == "free" else "匹配资深房间")
            frame, _ = self.confirm_room_join(attempt)
            stage = self.room_stage(frame)
        self.matched = True
        if song_mode == "system":
            # 系统抽歌动画期间不提名、不操作。只由实际准备页或已准备页接续。
            if stage in MATCHING_STAGES:
                if on_matching is not None:
                    # 5V5 准备倒计时短。已确认组队后先建立无触点连接，随后丢弃旧的匹配帧。
                    report["joined_room"] = True
                    on_matching()
                    frame = None
                frame, stage = self.wait_room_stage({"ready", "cancel"}, first_frame=frame)
            if stage not in {"ready", "cancel"}:
                raise RuntimeError("5V5 尚未确认系统选曲后的准备页，拒绝投票")
        elif stage == "matching":
            frame, stage = self.wait_room_stage({"select", "shuffle", "ready", "cancel"}, first_frame=frame)
        if stage == "select":
            write_image(directory / "song-vote.png", frame)
            report["song_vote"] = {"mode": song_mode, "scope": "nomination_only"}
            if song_mode == "random":
                self.tap_page("cooperative_select", 908, 536, "提交随机选曲（おまかせ）")
            else:
                self.tap_page("cooperative_select", 1070, 543, "提交当前歌曲")
            self.resume_selection = False
            self.resume_stage = None
            frame, stage = self.wait_room_stage({"ready", "cancel"})
        elif stage == "shuffle":
            frame, stage = self.wait_room_stage({"ready", "cancel"}, first_frame=frame)
        if stage == "cancel":
            report["ready_confirmed"] = True
            self.resume_stage = "cancel"
            return None, frame
        self.resume_stage = None
        for _ in range(3):
            mode = self.ocr.read(frame, (125, 646, 239, 687))
            if is_light_mode(mode):
                report["background"] = asdict(mode)
                break
            self.tap_page("cooperative_ready", 182, 667, "切换到轻量演出")
            self.pause(.2)
            frame = self.wait_page("cooperative_ready", 8)
        else:
            raise RuntimeError("协力轻量背景未确认，拒绝使用未知背景开演")
        frame = self.screenshot()
        self.guard_room(frame)
        if self.room_stage(frame) != "ready":
            report["ready_auto_advanced"] = True
            return None, frame
        self.request_difficulty(difficulty, report)
        last_error = ""
        previous = None
        for _ in range(2):
            frame = self.screenshot()
            self.guard_room(frame)
            if self.room_stage(frame) != "ready":
                # 难度点击与倒计时归零可能落在同一帧。不能再等八秒已消失的准备按钮。
                report["ready_auto_advanced"] = True
                return None, frame
            try:
                identity = self.matcher.match(frame, difficulty, "cooperative_prepare")
                self.record_identity_check(report, "preparation")
            except ValueError as error:
                last_error = str(error)
                self.record_identity_check(report, "preparation", error=last_error)
                previous = None
            else:
                if previous is not None and previous.song_id == identity.song_id:
                    return identity, frame
                previous = identity
            self.pause(.08)
        report["preparation_identity_error"] = last_error or "准备页歌曲未取得两帧一致确认"
        # 倒计时期间不调用会同步等待 MFA 的嵌套日志任务。
        print("准备页身份未确认，等待开场封面、标题和实际难度", flush=True)
        return None, frame

    def submit_ready(self, identity, report):
        frame = self.screenshot()
        self.guard_room(frame)
        stage = self.observe_room_progress(frame)
        if stage != "ready":
            # 已自动准备或进入加载时，沿原房间等待最终封面，不补点取消、不退房。
            if stage == "cancel":
                report["ready_confirmed"] = True
            report["ready_auto_advanced"] = True
            return frame
        difficulty = identity.difficulty if identity is not None else report["requested_difficulty"]
        if report.get("ready_auto_advanced") and not report.get("difficulty_requested"):
            # 倒计时动画短暂遮住按钮后又恢复时，补做尚未发出的难度选择。
            self.request_difficulty(difficulty, report)
            self.pause(.08)
            frame = self.screenshot()
            self.guard_room(frame)
            if self.observe_room_progress(frame) != "ready":
                return frame
        try:
            actual = self.matcher.match(frame, difficulty, "cooperative_prepare")
            self.record_identity_check(report, "preparation")
        except ValueError as error:
            self.record_identity_check(report, "preparation", error=str(error))
            report["ready_identity_error"] = str(error)
            report["ready_difficulty_confirmed"] = cooperative_difficulty_selected(frame, difficulty)
            actual = None
        if identity is not None and actual is not None and actual.song_id != identity.song_id:
            raise RuntimeError("提交准备前歌曲已改变，未派发谱面触控")
        if actual is not None:
            report["ready_identity"] = actual.to_dict()
        # 识别标题可能跨过倒计时。点击前复查最新画面，按钮消失则进入只读开场识别。
        fresh = self.screenshot()
        self.guard_room(fresh)
        stage = self.observe_room_progress(fresh)
        if stage != "ready":
            report["ready_auto_advanced"] = True
            if stage == "cancel":
                report["ready_confirmed"] = True
            return fresh
        self.tap_preparation((1027, 591), "协力准备完成", report)
        return actual

    def start(self, chart, identity, report, directory, *, on_final_identity=None):
        def ready_action():
            if getattr(self, "resume_stage", None) == "cancel":
                frame = self.screenshot()
                self.guard_room(frame)
                self.observe_room_progress(frame)
                report["ready_confirmed"] = True
                self.resume_stage = None
                self.resume_selection = False
                return frame
            return self.submit_ready(identity, report)

        def loading_guard(frame):
            self.guard_room(frame)
            if not report.get("final_identity"):
                self.observe_room_progress(frame)
            if self.score(frame, "cooperative_cancel") >= self.navigator.threshold:
                report["ready_confirmed"] = True
            if self.score(frame, "cooperative_ready") >= self.navigator.threshold:
                report["ready_wait_frames"] = report.get("ready_wait_frames", 0) + 1

        def opening_deadline():
            progress = getattr(self, "room_progress", None)
            if not progress:
                self.room_progress = {"stage": "ready", "deadline": time.monotonic() + ROOM_WAIT_SECONDS}
            if time.monotonic() >= self.room_progress["deadline"]:
                raise RoomIdleTimeout("已准备／开场等待连续 180 秒无后续，清理后尝试 ESC 恢复")
            return self.room_progress["deadline"]

        return super().start(chart, identity, report, directory,
                             ready_action=ready_action, frame_guard=loading_guard,
                             identity_phase="cooperative_final", on_final_identity=on_final_identity,
                             opening_timeout=ROOM_WAIT_SECONDS, opening_deadline_provider=opening_deadline)

    def observe_play_state(self, directory, *, frame=None, requested_at=None):
        requested_at = time.perf_counter() if requested_at is None else requested_at
        guard = self.life_guard
        if requested_at - guard.last_sample_at < PLAY_OBSERVATION_INTERVAL:
            return
        guard.last_sample_at = requested_at
        frame, completed_at = self.checked_play_frame(frame)
        elapsed = requested_at - self.life_epoch
        if elapsed < 8:
            self.life_frames.append((elapsed, frame))
        if not hasattr(self, "life_recent_frames"):
            self.life_recent_frames, self.life_sample_images = deque(maxlen=8), deque(maxlen=240)
        # 沿用两秒采样，在内存中保留最近画面及整曲小区域；输入清理后才压缩写盘。
        self.life_recent_frames.append((elapsed, frame))
        sample = {"elapsed_s": elapsed}
        self.life_sample_images.append((sample, frame[16:60, 970:1188].copy(), frame[380:470, 470:815].copy()))
        previous_samples = guard.samples
        try:
            sample["playfield_visible"] = self.observe_cooperative_playfield(frame, directory)
            if not sample["playfield_visible"]:
                sample["zero_streak"] = guard.zero_streak
                return

            def read_zero(image):
                template = getattr(self.navigator, "zero_life_template", None)
                if isinstance(template, ZeroLifeTemplate):
                    score = template.score(image, (1090, 16, 1187, 45))
                    self.last_report.setdefault("life_monitor", {})["zero_template_score"] = score
                    sample["zero_template_score"] = score
                    return score >= .90
                try:
                    return self.read_optional_number(image, (1090, 16, 1187, 45)) == 0
                except ValueError:
                    return False

            depleted = self.life_guard.observe(frame, read_zero)
            sample["zero_streak"] = guard.zero_streak
            if depleted:
                # 先抛出保护异常让播放器释放；PNG 压缩和文件写入留到清理后执行。
                self.life_zero_frame = frame
                self.last_report["life_zero_elapsed_s"] = elapsed
                raise LifeDepleted("协力连续两帧生命零，释放触点后返回模拟器主页；本局不计数")
        finally:
            self.observe_tap_feedback(frame, requested_at, completed_at, sample.get("playfield_visible", False))
            self.record_performance_trace(elapsed, previous_samples, zero_template_score=sample.get("zero_template_score"))

    def settlement_page(self, frame):
        threshold = max(.90, self.navigator.threshold)
        if self.five_vs_five is not None and self.five_vs_five.team_result(frame):
            return "team_result"
        if ("cooperative_result_banner" in self.navigator.templates
                and "cooperative_total_score" in self.navigator.templates
                and self.score(frame, "cooperative_result_banner") >= threshold
                and self.score(frame, "cooperative_total_score") >= threshold):
            return "team_result"
        if self.score(frame, "cooperative_personal_result") >= threshold:
            return "personal_result"
        if self.score(frame, "home") >= threshold:
            return "home"
        return None

    def observe_cooperative_playfield(self, frame, directory):
        guard = self.life_guard
        if blank_transition(frame):
            guard.playfield_missing_frames = guard.zero_streak = 0
            guard.abnormal_page, guard.abnormal_frames = None, 0
            return False
        pause_score = self.score(frame, "playing")
        life_score = self.navigator.match(frame, "life_hud", LIFE_HUD_AREA)[0]
        life_visible = life_score >= self.navigator.threshold
        visible = pause_score >= self.navigator.threshold or life_visible
        page, candidates = None, []
        if visible:
            guard.playfield_missing_frames = 0
            guard.abnormal_page, guard.abnormal_frames = None, 0
            guard.hud_seen |= life_visible
            if pause_score < self.navigator.threshold:
                guard.pause_fallback_frames += 1
        else:
            guard.playfield_missing_frames += 1
            # 控件缺失只能说明本帧未知；必须另有明确页面证据，不能把特效当作结束。
            threshold = max(.90, self.navigator.threshold)
            for name in ("home", "title_screen", "cooperative_room", "cooperative_matching",
                         "cooperative_select", "cooperative_disbanded"):
                if name in self.navigator.templates and self.score(frame, name) >= threshold:
                    candidates.append(name)
            if ("cooperative_disbanded_dialog" in self.navigator.templates
                    and self.score(frame, "cooperative_disbanded_dialog") >= threshold
                    and self.score(frame, "cooperative_disbanded_dialog_ok") >= threshold):
                candidates.append("cooperative_disbanded_dialog")
            settlement = self.settlement_page(frame)
            if settlement and settlement != "home":
                candidates.append(settlement)
            if "live_failed" in self.navigator.templates:
                failed_score = self.score(frame, "live_failed")
                clear_score = self.score(frame, "live_clear")
                if failed_score >= threshold and failed_score > clear_score + .04:
                    candidates.append("live_failed")
            # 互相矛盾的页面匹配不累计；下一次仍按正常采样间隔获取新画面。
            page = candidates[0] if len(candidates) == 1 else None
            if page is None:
                guard.abnormal_page, guard.abnormal_frames = None, 0
            elif getattr(guard, "abnormal_page", None) == page:
                guard.abnormal_frames += 1
            else:
                guard.abnormal_page, guard.abnormal_frames = page, 1
                self.playback_candidate_frame = frame
        if not life_visible:
            guard.zero_streak = 0
        report = getattr(self, "last_report", None)
        if isinstance(report, dict):
            report["playfield_monitor"] = {
                "pause_score": pause_score, "life_hud_score": life_score,
                "consecutive_missing": guard.playfield_missing_frames,
                "pause_fallback_frames": guard.pause_fallback_frames,
                "abnormal_page": page, "confirmation_frames": getattr(guard, "abnormal_frames", 0),
                "candidate_pages": candidates, "sample_interval_s": PLAY_OBSERVATION_INTERVAL,
                "unknown_frames_keep_playing": True,
            }
        if getattr(guard, "abnormal_frames", 0) >= 2:
            self.playback_interrupted_frame = frame
            raise CooperativePlaybackInterrupted(f"协力演奏期间连续确认 {page} 页面；释放后进入恢复等待")
        # 暂停按钮可保护连续输入，但不能替代 LIFE 标签来验证生命零。
        return life_visible

    def background_game(self, report, directory, reason):
        def log_exit(message):
            self.safe_log("已返回模拟器主页，游戏已在后台" if reason == "life_zero" else message)
        return exit_to_emulator_home(self.device, report, directory, reason, log_exit,
                                     stop_requested=self.stop_requested)

    def read_result(self, frame):
        if self.score(frame, "cooperative_personal_result") < self.navigator.threshold:
            return None
        report = self.current_report
        if report is None:
            raise RuntimeError("协力结算缺少本局身份，拒绝读取旧成绩")
        try:
            expected = report.get("resolved_identity") or report["preparation_identity"]
            identity = self.matcher.match(frame, expected.get("difficulty", report["requested_difficulty"]), "cooperative_result")
            if identity.song_id != expected["song_id"]:
                raise ValueError("个人成绩页歌曲与本局歌曲不一致")
        except ValueError as error:
            report["result_identity_error"] = str(error)
            return None
        report["result_identity"] = identity.to_dict()
        boxes = {"perfect": (302, 391, 384, 434), "great": (302, 435, 384, 475),
                 "good": (302, 479, 384, 519), "bad": (302, 522, 384, 562), "miss": (302, 565, 384, 605)}
        values, errors = {}, {}
        for key, box in boxes.items():
            try:
                values[key] = self.read_judgement_number(frame, box)
            except ValueError as error:
                values[key] = None
                errors[key] = str(error)
        report["partial_judgements"] = {**values, "errors": errors, "complete": not errors}
        if errors:
            return None
        for key, box in {"late": (448, 514, 554, 542), "fast": (556, 514, 638, 542),
                         "flick": (609, 557, 643, 590), "combo": (536, 390, 668, 435),
                         "score": (282, 205, 670, 274)}.items():
            try:
                values[key] = self.read_optional_number(frame, box)
            except ValueError:
                values[key] = None
        return LiveResult(**values)

    def collect(self, report, directory):
        deadline = time.monotonic() + 180
        cleared, failed, previous, result = False, False, None, None
        result_wait_started = None
        result_skipped = False
        end_guard = LiveEndGuard(self.navigator, report,
                                 life_seen=getattr(getattr(self, "life_guard", None), "hud_seen", False),
                                 require_settlement=True)
        index = 0
        self.current_report = report

        def inspect(frame):
            nonlocal cleared, failed, previous, result, result_wait_started
            clear_score = self.navigator.match(frame, "live_clear")[0]
            failed_score = self.navigator.match(frame, "live_failed")[0] if "live_failed" in self.navigator.templates else 0
            personal = self.score(frame, "cooperative_personal_result") >= self.navigator.threshold
            page = self.settlement_page(frame)
            if page is None and clear_score >= self.navigator.threshold and clear_score > failed_score + .04:
                page = "live_clear"
            if page is None and failed_score >= self.navigator.threshold and failed_score > clear_score + .04:
                page = "live_failed"
            end_guard.observe(frame, settlement_page=page)
            if end_guard.ended and end_guard.confirmed_page == "live_clear":
                cleared = True
                report["live_status"] = "cleared"
                write_image(directory / "live-clear.png", frame)
            if end_guard.ended and end_guard.confirmed_page == "live_failed":
                failed = True
                report["live_status"] = "failed"
                raise LifeDepleted("连续两帧确认游戏 LIVE FAILED，释放后切出游戏")
            if personal:
                result_wait_started = result_wait_started or time.monotonic()
                candidate = self.read_result(frame)
                self.record_settlement_screenshot(directory / "personal-result-last.png", frame)
                if candidate is not None:
                    values = candidate.to_dict()
                    report.setdefault("result_readings", [])
                    if len(report["result_readings"]) < 12:
                        report["result_readings"].append(values)
                    if previous is not None and all(getattr(previous, key) == getattr(candidate, key) for key in JUDGEMENTS):
                        # 可选数字只在两帧一致时保存；动画数字或缺失数据不会被补成零。
                        for key in ("late", "fast", "flick", "combo", "score"):
                            if getattr(previous, key) != getattr(candidate, key):
                                values[key] = None
                        expected = report["chart"]["total_note_count"]
                        values["expected_total"] = expected
                        values["total_matches_chart"] = type(expected) is int and expected > 0 and values["total"] == expected
                        result = report["judgements"] = values
                        report["result_status"] = "recorded" if values["total_matches_chart"] else "note_count_mismatch"
                        write_image(directory / "result.png", frame)
                        _write_json(directory / "report.json", report)
                    previous = candidate
                else:
                    previous = None
                    # 已取得本局两帧一致成绩后，后续动画中的漏读不能抹掉已保存的成绩。
            else:
                previous = None
            return personal, max(clear_score, failed_score) >= self.navigator.threshold

        while time.monotonic() < deadline:
            frame = self.screenshot()
            if blank_transition(frame):
                end_guard.observe(frame)
                self.pause(.3)
                continue
            personal, banner_visible = inspect(frame)
            if self.score(frame, "home") >= self.navigator.threshold:
                if failed:
                    raise LifeDepleted("游戏判定协力演出失败，释放后切出游戏")
                if not end_guard.ended:
                    self.pause(.2)
                    continue
                report["returned_home"] = True
                report["performance_completed"] = True
                report["completed"] = result is not None and result.get("total_matches_chart") is True
                if result is None:
                    report["result_status"] = "incomplete"
                    report["settlement_warning"] = "个人判定未完整读取，保存部分数据并继续下一曲"
                elif not result["total_matches_chart"]:
                    report["settlement_warning"] = "个人音数未匹配本地谱面，保留实际数字并继续下一曲"
                return
            if self.score(frame, "playing") >= self.navigator.threshold and not banner_visible:
                # 全部输入结束后仍等实际页面切换，演奏画面内不发送 BACK。
                self.pause(.3)
                continue
            if not end_guard.ended:
                self.pause(.2)
                continue
            if personal and result is None and not result_skipped:
                _write_json(directory / "report.json", report)
                if time.monotonic() - result_wait_started < 8:
                    self.pause(.2)
                    continue
                report["result_status"] = "incomplete"
                result_skipped = True
                self.safe_log("协力个人判定暂未完整读取：保留证据并继续结算")
            if index < 40:
                self.record_settlement_screenshot(directory / f"settlement-{index:02d}.png", frame)
                index += 1
            # 与单人结算保持一致：加速后重新取帧，成绩先持久化，再用 BACK 推进到实际主页。
            self.device.tap(1279, 719)
            self.pause(1.0)
            confirmation = self.screenshot()
            if blank_transition(confirmation):
                end_guard.observe(confirmation)
                self.pause(.3)
                continue
            personal, _ = inspect(confirmation)
            if self.score(confirmation, "home") >= self.navigator.threshold:
                continue
            if personal and result is None and not result_skipped:
                self.pause(.2)
                continue
            if self.score(confirmation, "playing") >= self.navigator.threshold:
                continue
            if np.mean(confirmation.max(axis=2) < 15) > .95:
                self.pause(.4)
                continue
            self.navigator._check_stop()
            self.device.back()
            self.pause(.8)
        raise TimeoutError("协力结算或返回主页超时")

    def save_evidence(self, report, directory):
        detailed = super().save_evidence(report, directory, extra_images=(
            ("playback_candidate_frame", "playfield-candidate.png"),
            ("playback_interrupted_frame", "playback-interrupted.png"),
            ("life_zero_frame", "life-zero.png"),
        ))
        if detailed:
            self.save_recovery_evidence(report, directory)
            for index, (when, frame) in enumerate(getattr(self, "life_recent_frames", ())):
                name = f"life-recent-{index:02d}.png"
                write_image(directory / name, frame)
                report.setdefault("life_recent_frames", []).append({"elapsed_s": when, "path": name})
            for index, (sample, hud, judgement) in enumerate(getattr(self, "life_sample_images", ())):
                names = {"hud_path": f"life-sample-{index:03d}-hud.png",
                         "judgement_path": f"life-sample-{index:03d}-judgement.png"}
                write_image(directory / names["hud_path"], hud)
                write_image(directory / names["judgement_path"], judgement)
                report.setdefault("life_samples", []).append({**sample, **names})
        self.life_recent_frames, self.life_sample_images = deque(maxlen=8), deque(maxlen=240)

    @staticmethod
    def verify_playback(report):
        if not input_finished(report):
            raise RuntimeError("协力输入派发、设备执行或本轮释放不完整，不能计入完成")

    def run(self, count, difficulty, song_mode, offset_ms=0, *, room="free", bonus_consumption="current",
            recovery_mode="off", recovery_count=1, engine="legacy",
            play_failure_retry_count=0, tap_feedback_initial_step_ms=None):
        self.failure_retry_budget = FailureRetryBudget(
            play_failure_retry_count, on_change=getattr(self, 'failure_retry_changed', None))
        if (type(count) is not int or not 1 <= count <= 999 or difficulty not in COOPERATIVE_DIFFICULTIES
                or song_mode not in {"current", "random", "system"} or room not in {"free", "veteran"}
                or type(offset_ms) is not int or not -300 <= offset_ms <= 300
                or engine not in {"legacy", "native"}):
            raise ValueError("协力任务选项无效")
        if bonus_consumption != "current" and (type(bonus_consumption) is not int or not 0 <= bonus_consumption <= 10):
            raise ValueError("体力消耗只能沿用游戏设置或指定 0 到 10")
        if recovery_mode not in {"off", "small", "large"} or type(recovery_count) is not int or not 1 <= recovery_count <= 99:
            raise ValueError("协力回复选项无效")
        self.five_vs_five = FiveVsFivePages(self.ocr) if song_mode == "system" else None
        self.navigator.five_vs_five = self.five_vs_five
        task_label = "5V5 协力演出" if self.five_vs_five is not None else "协力谱面演出"
        self.completed_rounds = 0
        self.performed_rounds = 0
        self.round_rematches = 0
        self.entry_request_count = self.menu_request_count = 0
        self.entry_navigation = {}
        self.entry_deadline = None
        self.join_deadline = None
        self.resume_selection = False
        self.resume_stage = None
        self.room_progress = {}
        self.join_request_count = 0
        self.entry_notice_recovery = {"requests": 0, "closed": False}
        self.entry_notice_disqualified = False
        self.room_search_recovery = None
        self.runtime_recovery_episode = None
        bonus_snapshot = {}
        login_completed = False
        reports = []
        self.safe_log(f"{task_label}：已完成 0 / 总数 {count}；{'自由' if room == 'free' else '资深'}公房；{difficulty.upper()}")
        while self.performed_rounds < count:
            self.check_runtime_stop()
            self._failure_retry_event_id = uuid4().hex
            round_index = self.performed_rounds + 1
            directory = self.report_root / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
            self.make_report_directory(directory)
            self.current_directory = directory
            report = {"schema_version": 1, "live_mode": "cooperative", "started_at": datetime.now().astimezone().isoformat(),
                      "round": round_index, "total_rounds": count, "requested_difficulty": difficulty,
                      "song_mode": song_mode, "room": room, "engine": engine, "timing_offset_ms": offset_ms,
                      "requested_bonus_consumption": bonus_consumption, "completed": False,
                      "recovery_settings": {"mode": recovery_mode, "count": recovery_count}, "attempts": [],
                      "life_zero_policy": "release_then_android_home_and_stop"}
            if bonus_snapshot:
                # 新报告可能先在连接或入口失败，仍须说明本任务已确认的消耗来源。
                report["bonus"] = dict(bonus_snapshot, confirmation_source="task_snapshot")
            self.current_report = self.last_report = report
            self.recovery_sample_frames = deque(maxlen=8)
            self.recovery_observation_count = 0
            self.life_guard, self.life_frames, self.anchor_frames = LifeGuard(bar_area=COOPERATIVE_LIFE_BAR), [], []
            self.life_recent_frames, self.life_sample_images = deque(maxlen=8), deque(maxlen=240)
            report["report_path"] = str(directory / "report.json") if enabled() else None
            native_player = None
            runtime_error = None
            try:
                if not login_completed:
                    login = getattr(self, 'startup_login', None)
                    if login is not None:
                        report['startup_login'] = login()
                    login_completed = True
                self.device.preflight()
                self.open_rooms()
                if bonus_snapshot or not (self.resume_selection or self.resume_stage):
                    self.prepare_task_bonus(bonus_consumption, report, directory, bonus_snapshot,
                                            return_page="cooperative_room")
                while True:
                    self.check_runtime_stop()
                    attempt = len(report["attempts"]) + 1
                    native_player = None
                    self.life_guard, self.life_frames = LifeGuard(bar_area=COOPERATIVE_LIFE_BAR), []
                    self.life_recent_frames, self.life_sample_images = deque(maxlen=8), deque(maxlen=240)
                    self.anchor_frames = []
                    attempt_dir = directory / f"attempt-{attempt}"
                    make_directory(attempt_dir, )
                    self.current_directory = attempt_dir
                    self.begin_performance_trace()
                    attempt_report = {"attempt": attempt, "status": "preparing"}
                    report["attempts"].append(attempt_report)
                    try:
                        if not (self.resume_selection or self.resume_stage):
                            available = available_commit_bytes()
                            if available is not None and available < OPENING_FRAME_BYTES:
                                report["available_commit_bytes"] = available
                                raise MemoryError(f"入房前电脑内存不足，Windows 仅剩 {available // 2**20} MiB 可提交，未用药或入房")
                            self.ensure_bonus_available(recovery_mode, recovery_count, report, directory)
                        def prepare_native(initial_events=None, initial_chart=None):
                            nonlocal native_player
                            from .native_player import NativePlayer
                            feedback = (self.tap_feedback_options(attempt_report, initial_chart, tap_feedback_initial_step_ms)
                                        if initial_chart is not None else {})
                            native_player = NativePlayer(self.device.controller, initial_events, attempt_dir, self.stop_requested,
                                                         idle_observer=lambda: self.observe_play_state(attempt_dir),
                                                         observation_interval=PLAY_OBSERVATION_INTERVAL,
                                                         observation_budget=.30,
                                                         **self.native_observation_options(attempt_dir), **feedback)
                            report["playback"] = native_player.report
                            native_player.prepare()

                        warmup = {"on_matching": prepare_native} if engine == "native" and song_mode == "system" else {}
                        identity, frame = self.choose(room, difficulty, song_mode, report, attempt_dir, **warmup)
                        report["joined_room"] = bool(getattr(self, "matched", False))
                        if identity is not None:
                            report["preparation_identity"] = identity.to_dict()
                        write_image(attempt_dir / "prepare.png", frame)
                        chart, events = None, None

                        def prepare_chart(actual):
                            nonlocal chart, events, native_player
                            if (chart is not None and report["chart"]["music_id"] == actual.song_id
                                    and report["chart"]["difficulty"] == actual.difficulty):
                                return chart
                            try:
                                entry = self.repository.songs[actual.song_id]["charts"][actual.difficulty]
                                chart = parse_sus(self.repository.load_chart(actual.song_id, actual.difficulty))
                                events = compile_touches(chart)
                                report["chart"] = {key: entry[key] for key in ("music_id", "difficulty", "sha256", "path", "total_note_count")}
                                self.set_performance_trace_plan(events)
                            except (KeyError, FileNotFoundError, ValueError) as error:
                                report["chart_error"] = f"{type(error).__name__}: {error}"
                                raise MissingCooperativeChart(f"实际抽选歌曲的本地谱面缺失或校验失败：{error}") from error
                            report["chart"].update(duration=chart.duration, planned_actions=len(events))
                            if native_player is not None:
                                native_player.bind_plan(events, **self.tap_feedback_options(
                                    attempt_report, chart, tap_feedback_initial_step_ms))
                            return chart

                        def prepare_final(actual):
                            if identity is not None and actual.song_id != identity.song_id:
                                raise RuntimeError("准备页与最终封面的歌曲不同，拒绝触控")
                            report["resolved_identity"] = actual.to_dict()
                            return prepare_chart(actual)

                        # 即使准备页歌曲不明也先建立无触点连接，避免开场确认后才启动设备进程而错过首音。
                        if identity is not None:
                            prepare_chart(identity)
                        if engine == "native" and native_player is None:
                            prepare_native(events, chart)
                        _write_json(directory / "report.json", report)
                        if identity is not None:
                            print(f"抽选结果：{identity.song_id} {identity.title} {difficulty.upper()}，等待实际开场", flush=True)
                        epoch = self.start(chart, identity, report, attempt_dir, on_final_identity=prepare_final)
                        fit = report.get("start_anchor", {}).get("fit") or {}
                        opening_checks = report.get("identity_checks", {}).get("opening", ())
                        if native_player is not None and (fit.get("gold_tap_pair_guard")
                                or opening_checks and "initial_title" in opening_checks[-1]):
                            confirm_native_startup_margin(epoch, events[0].time, offset_ms, report)
                        report["ready_confirmed"] = True
                        self.life_epoch = epoch
                        report["phase"] = "playing"
                        playback_error = None
                        try:
                            if native_player is not None:
                                self.play_native(native_player, epoch, offset_ms, report=report)
                            else:
                                self.play(events, epoch, offset_ms, report, attempt_dir)
                        except Exception as error:
                            playback_error = error
                            report["playback_error"] = f"{type(error).__name__}: {error}"
                            monitor = report.get("playfield_monitor", {})
                            if (isinstance(error, LifeDepleted) or self.life_guard.zero_confirmed
                                    or (monitor.get("abnormal_page") == "live_failed" and monitor.get("confirmation_frames", 0) >= 2)):
                                report["death_confirmed"] = True
                        finally:
                            if native_player is not None:
                                self.close_pending_player(native_player, report, directory,
                                                          cancelled=isinstance(playback_error, InterruptedError) or self.stop_requested())
                                native_player = None
                        report.setdefault("life_monitor", {}).update(
                            samples=self.life_guard.samples, zero_confirmed=self.life_guard.zero_confirmed,
                            zero_detector="full_value_template" if isinstance(
                                getattr(self.navigator,"zero_life_template",None),ZeroLifeTemplate) else "numeric_ocr")
                        if self.stop_requested():
                            raise InterruptedError("用户已停止协力，触点已释放")
                        if not release_finished(report):
                            raise RuntimeError("协力触点释放未确认，禁止继续操作页面")
                        if playback_error is not None:
                            raise playback_error
                        # 输入异常不能伪装成结算成功；保留原失败并清理，外层等待安全页面或真实死亡。
                        self.verify_playback(report)
                        report["phase"] = "settlement"
                        self.collect(report, directory)
                        report["performance_completed"] = report.get("returned_home") is True and input_finished(report)
                        attempt_report["status"] = report.get("live_status", "ended")
                        break
                    except RoomDisbanded as error:
                        matching_timeout = isinstance(error, RoomMatchingTimeout)
                        attempt_report.update(status="matching_timeout" if matching_timeout else "disbanded", error=str(error))
                        if native_player is not None:
                            closing_player = native_player
                            self.close_pending_player(closing_player, report, directory)
                            native_player = None
                            attempt_report["playback"] = dict(closing_player.report)
                        playback = report.get("playback")
                        if (getattr(self, "pending_native_player", None) is not None
                                or report.get("phase") in {"playing", "settlement"}
                                or playback is not None and (playback.get("sent_actions", 0)
                                    or playback.get("executed_actions", 0) or not release_finished(report))):
                            raise RuntimeError("已进入演奏或触点释放未确认，禁止重匹配并重放") from error
                        self.check_runtime_stop()
                        self.save_evidence(report, attempt_dir)
                        _write_json(directory / "report.json", report)
                        self.return_after_disbanded(attempt_report, attempt_dir)
                        self.check_runtime_stop()
                        # 已经退回选房页。下一次搜索只沿用任务设置，不接续旧房的准备状态和计时。
                        self.matched, self.resume_selection, self.resume_stage = False, False, None
                        self.join_deadline = self.room_search_recovery = None
                        self.room_progress = {}
                        self.round_rematches += 1
                        self.safe_log(f"{'成员匹配超时' if matching_timeout else '房间解散'}，已返回选房页，"
                                      f"继续匹配{'自由' if room == 'free' else '资深'}房间（第 {self.round_rematches} 次重匹配）")
                        for key in ("joined_room", "room_progress", "room_search_recovery", "entry_search_observed",
                                    "preparation_identity", "preparation_identity_error", "ready_identity", "ready_identity_error",
                                    "ready_confirmed", "ready_auto_advanced", "ready_difficulty_confirmed", "difficulty_requested",
                                    "opening_difficulty_change", "preparation_input_errors",
                                    "preplay_life_monitor", "life_monitor", "ready_wait_frames", "final_identity_attempts",
                                    "unconfirmed_identity", "opening_evidence", "song_vote", "background",
                                    "final_identity", "resolved_identity", "identity_checks", "chart", "playback"):
                            if key in report:
                                attempt_report[key] = report.pop(key)
                    except Exception as error:
                        if isinstance(error, RoomIdleTimeout):
                            attempt_report["status"] = "room_timeout"
                        report.setdefault("failure_reason", f"{type(error).__name__}: {error}")
                        if isinstance(error, LifeDepleted):
                            report["death_confirmed"] = True
                        raise
                    finally:
                        if native_player is not None:
                            self.close_pending_player(native_player, report, directory,
                                                      cancelled=self.stop_requested() or report.get("failure_reason", "").startswith("InterruptedError:"))
                            native_player = None
                report["completed"] = bool(report.get("returned_home")
                                           and report.get("live_status") in {"cleared", "ended"}
                                           and report.get("judgements", {}).get("total_matches_chart") is True)
            except Exception as error:
                report["completed"] = False
                report.setdefault("error", f"{type(error).__name__}: {error}")
                report["cancelled"] = self.stop_requested() or isinstance(error, InterruptedError)
                report["death_confirmed"] = (report.get("death_confirmed", False) or isinstance(error, LifeDepleted)
                                             or self.life_guard.zero_confirmed)
                if report['death_confirmed']:
                    self.record_retry_death(report)
                report["joined_room"] = report.get("joined_room", False) or bool(getattr(self, "matched", False))
                if not report["cancelled"] and not report["death_confirmed"]:
                    report["skipped_after_input"] = (report.get("playback") or {}).get("sent_actions", 0) > 0
                    self.check_memory_failure(report, error)
                if not report["cancelled"]:
                    try:
                        # 先保存实际失败页；HOME 后另存桌面，避免把退出后的截图当作识别失败证据。
                        write_image(directory / "failure.png", self.device.screenshot())
                    except (MemoryError, cv2.error) as image_error:
                        self.check_memory_failure(report, image_error)
                    except Exception:
                        pass
                if report["death_confirmed"] and not report["cancelled"]:
                    self.record_retry_death(report)
                    self.finish_death(report, directory)
                    runtime_error = LifeDepleted(report.get("failure_reason", str(error)))
                else:
                    runtime_error = error
            finally:
                report["finished_at"] = datetime.now().astimezone().isoformat()
                self.persist_runtime_report(report, directory)
            # JSON、CSV 与释放证据全部落盘后才更新进度；写入失败不能伪装成完成。
            reports.append(report)
            if report.get('death_confirmed') and not report.get('cancelled'):
                if self.retry_dead_performance(report, directory):
                    continue
            if report.get("cancelled") or report.get("death_confirmed"):
                raise runtime_error or InterruptedError("用户已停止协力")
            if runtime_error is not None:
                if isinstance(runtime_error, RuntimeRecoveryExhausted):
                    raise runtime_error
                try:
                    self.recover_runtime_failure(report, directory, runtime_error)
                except LifeDepleted as death_error:
                    if self.retry_dead_performance(report, directory):
                        continue
                    if (report.get("background_exit", {}).get("touch_cleanup") == "no_gameplay_started"
                            and not report.get("playback")):
                        raise LifeDepleted(f"{runtime_error}；本局未派发谱面动作，恢复等待中确认死亡，已返回模拟器主页") from death_error
                    raise
                if not report.get("performance_completed"):
                    continue
                # 恢复后的 JSON 和同 run CSV 更新成功才计数；禁日志沿用相同内存完成门槛。
                self.persist_runtime_report(report, directory)
            if report["completed"]:
                self.completed_rounds += 1
            if report.get("performance_completed"):
                self.performed_rounds += 1
                self.round_rematches = 0
                self.entry_request_count = self.menu_request_count = 0
                self.entry_navigation = {}
                self.entry_deadline = None
                self.join_deadline = None
                self.join_request_count = 0
                self.room_progress = {}
                self.entry_notice_recovery = {"requests": 0, "closed": False}
                self.entry_notice_disqualified = False
                self.room_search_recovery = None
                self.runtime_recovery_episode = None
            self.safe_log(f"{task_label}：已完成 {self.performed_rounds} / 总数 {count}；完整成绩 {self.completed_rounds}；{("报告 " + directory.name) if enabled() else "本局未写入日志"}")
            if report.get("settlement_warning"):
                self.safe_log(f"{report['settlement_warning']}；已演出 {round_index}/{count}，完整记录 {self.completed_rounds}")
            if report.get("judgements"):
                values = report["judgements"]
                self.safe_log(f"PERFECT {values['perfect']}，GREAT {values['great']}，GOOD {values['good']}，BAD {values['bad']}，MISS {values['miss']}；PERFECT 占比 {values['perfect_rate']:.2%}")
        return reports
