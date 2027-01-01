from __future__ import annotations

from collections import deque
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np

from . import native_engine
from .chart_player import validate_touches
from .native_minitouch import NativeMinitouchDevice
from .native_observation import NativeObservation
from .tap_feedback import TapFeedback

OFFSET_FIELDS = ("down_ms", "up_ms", "move_ms", "wait_ms", "interval_ms")
GAME_PHASE_FEEDBACK_VERSION = 1


class NativeStartupRejected(RuntimeError):
    """Native 时间轴在零派发阶段拒绝启动；由任务在严格释放后决定安全退出。"""


def offsets_from_dict(values: dict):
    offsets = native_engine.module().TouchLatencyOffsets()
    for field in OFFSET_FIELDS:
        value = float(values.get(field, 0))
        if not math.isfinite(value) or abs(value) > 100:
            raise ValueError("Native 命令耗时配置无效")
        setattr(offsets, field, value)
    return offsets


def offsets_to_dict(offsets):
    return {field: float(getattr(offsets, field)) for field in OFFSET_FIELDS}


class NativePlayer:
    """在开演前准备设备，身份与首音锁定后发布 C++ 生成的滚动脚本。"""

    def __init__(self, controller, events, directory: Path, stop_requested, *, latency_offsets=None,
                 idle_observer=None, device=None, clock=time.perf_counter, sleeper=time.sleep,
                 observation_interval=.75, observation_budget=None,
                 async_observation=False, observation_request=None, captured_frame_observer=None,
                 observation_invalidated=None,
                 tap_feedback_initial_step_ms=None, tap_feedback_chart=None):
        if (not math.isfinite(observation_interval) or observation_interval <= 0
                or observation_budget is not None and (not math.isfinite(observation_budget) or observation_budget < 0)):
            raise ValueError("演奏保护采样间隔或耗时预算无效")
        self.events = self.timeline = None
        self._plan_frozen = False
        self.directory = Path(directory)
        self.stop_requested, self.clock, self.sleeper = stop_requested, clock, sleeper
        self.idle_observer, self.last_observation = idle_observer, -math.inf
        self.observation_interval = observation_interval
        self.observation_budget = observation_budget
        self.async_observation = None
        if async_observation:
            if observation_request is None or captured_frame_observer is None:
                raise ValueError("Native 异步观察缺少截图请求或已采集画面回调")
            self.async_observation = NativeObservation(observation_request, captured_frame_observer,
                interval=observation_interval, invalidate=observation_invalidated, clock=clock,
                stop_requested=stop_requested)
        self.tap_feedback = None
        self.tap_feedback_observation = None
        self.visual_clock = None
        self.visual_anchor = None
        self.game_phase_correction_ms = 0.0
        self.game_phase_reason = "tap-feedback"
        self.published_game_phase_ms = 0.0
        self.pending_game_phase_application = None
        self.playback_epoch = None
        self.action_receipts = []
        self.action_receipt_capacity = 0
        module = native_engine.module()
        self.compiler = module.ScriptCompiler()
        self.wait_recovery = native_engine.WAIT_RECOVERY
        if self.wait_recovery and not hasattr(self.compiler, "confirm_wait_overrun"):
            raise RuntimeError("等待恢复需要新版 Native，请重新构建并部署")
        self.wait_overrun = 0.
        self.slow_waits = 0
        self.clock_invalid = False
        self.last_guest_end = None
        self.calibrator = module.LatencyCalibrator()
        self.offsets = offsets_from_dict(latency_offsets or {})
        self.compiler.set_offsets(self.offsets)
        if device is None:
            info = controller.info
            if not isinstance(info, dict) or not info.get("adb_path") or not info.get("adb_serial"):
                raise RuntimeError("Native 需要当前 MFA 控制器的 ADB 连接信息，请重新连接模拟器")
            device = NativeMinitouchDevice(info["adb_path"], info["adb_serial"], jlog_path=directory / "native-jlog.jsonl")
        self.device = device
        self.cursor = 0
        self.expected = deque()
        self.pending_receipts = []
        self.active = set()
        self.drift = []
        self.planned_drift = []
        self.wait_costs = deque(maxlen=64)
        self.clock_offset = None
        self.prepared = False
        self.report = {"engine": "native", "planned_actions": 0, "sent_actions": 0,
                       "executed_actions": 0, "release_confirmed": False, "chunks": 0,
                       "calibration_chunks": 0, "clock_basis": "probe-midpoint", "native_version": module.version(),
                       "game_phase_feedback_version": GAME_PHASE_FEEDBACK_VERSION,
                       "game_phase_feedback_enabled": False,
                       "game_phase_correction_ms": 0.0, "game_phase_applications": [],
                       "game_phase_rejections": []}
        self.report["device_clock_samples"] = []
        self.report["wait_recovery"] = {"enabled": self.wait_recovery, "bursts": 0,
                                        "held_estimates": 0, "extra_recovered_ms": 0.}
        self.capture_feedback_receipts = self.rapid_feedback = False
        if events is not None:
            self.bind_plan(events, tap_feedback_initial_step_ms=tap_feedback_initial_step_ms,
                           tap_feedback_chart=tap_feedback_chart)
        if idle_observer is not None:
            self.report["observation"] = {"interval_s": observation_interval, "samples": 0, "max_cost_ms": 0,
                                          "minimum_headroom_ms": max(.42, (observation_budget or 0) + .15) * 1000,
                                          "deferred_windows": 0}
        if self.async_observation is not None:
            self.report["observation"] = self.async_observation.report
            self.report["observation"].update(minimum_headroom_ms=max(.42, (observation_budget or 0) + .15) * 1000,
                                              deferred_windows=0)

    def bind_plan(self, events, *, tap_feedback_initial_step_ms=None, tap_feedback_chart=None):
        # 协力可先建立无触点连接，最终封面确认实际难度后再确定计划。启动或清理后绝不换谱。
        if self._plan_frozen or self.report["sent_actions"] or self.expected or self.active:
            raise RuntimeError("Native 已启动或正在清理，禁止替换谱面")
        validate_touches(events)
        timeline = native_engine.module().Timeline([asdict(event) for event in events])
        if tap_feedback_initial_step_ms is not None and tap_feedback_chart is None:
            raise ValueError("普通单键反馈缺少源谱面")
        self.tap_feedback = (None if tap_feedback_initial_step_ms is None else
                             TapFeedback(tap_feedback_chart, events, tap_feedback_initial_step_ms))
        self.events, self.timeline = events, timeline
        self.action_receipt_capacity = min(max(16384, len(events)), 262144)
        self.report["planned_actions"] = len(events)
        self.visual_clock = None
        for key in ("tap_feedback", "visual_clock", "native_touch_receipts"):
            self.report.pop(key, None)
        if self.tap_feedback is not None:
            if not hasattr(self.timeline, "try_set_tap_feedback_phase"):
                self.tap_feedback.report.update(status="unavailable", effective=False,
                    reason="native_api_unavailable")
            self.report["tap_feedback"] = self.tap_feedback.report
        self.capture_feedback_receipts = bool(self.tap_feedback is not None and self.tap_feedback.report["effective"])
        self.report.update(game_phase_feedback_enabled=self.capture_feedback_receipts,
            game_phase_feedback_source="tap_feedback" if self.capture_feedback_receipts else None)
        self.rapid_feedback = False
        if native_engine.VISUAL_CLOCK and self.capture_feedback_receipts:
            try:
                from .visual_clock import VisualClock
                if not all(hasattr(self.timeline, name) for name in ("try_set_visual_clock_phase", "next_for_feedback")):
                    raise RuntimeError("视觉时间轴纠偏需要新版 Native")
                self.visual_clock = VisualClock(tap_feedback_chart, self.tap_feedback)
                self.report["visual_clock"] = self.visual_clock.report
                self.rapid_feedback = True
                self.report["tap_feedback"]["rapid_scheduling"] = True
            except Exception as error:
                self.report["visual_clock"] = {"enabled": True, "effective": False,
                                               "status": "unavailable", "error": str(error)}
        if self.capture_feedback_receipts:
            self.report["native_touch_receipts"] = {"schema_version": 1, "status": "pending-release",
                "path": str((self.directory / "native-touch-receipts.jsonl").resolve()),
                "planned_actions": len(events), "captured_actions": 0,
                "capacity": self.action_receipt_capacity, "truncated": False, "dropped_actions": 0}

    def check_stop(self):
        if self.stop_requested():
            raise InterruptedError("用户已停止 Native 谱面演出")

    def prepare(self):
        self.check_stop()
        self.device.start()
        self.check_stop()
        if self.device.max_contacts < 10:
            raise RuntimeError("Native 设备不足十个触点，拒绝开演")
        self.rotation = self.device.surface_rotation
        if self.rotation == 0 and self.device.max_y > self.device.max_x:
            self.rotation = 1
        self.cursor, _ = self.device.log_records_since(0)
        expected = deque(("c", "w 0", "c"))
        sent_at = self.clock()
        # 无触点探测只建立设备时钟关联；正式演奏的回执与耗时窗口从 start 重新计数。
        self.device.publish("c\nw 0\nc\n")
        deadline = self.clock() + 2
        while expected and self.clock() < deadline:
            self.check_stop()
            self.cursor, records = self.device.log_records_since(self.cursor)
            for line, received in records:
                event = native_engine.parse_minitouch_log(line)
                if event is None:
                    continue
                command = event["command"].strip()
                if not expected or command != expected.popleft():
                    raise RuntimeError("Native 无触点探测回执顺序不匹配")
                if command == "w 0":
                    self.clock_offset = sent_at + (received - sent_at) / 2 - event["start_ms"] / 1000
                    self.report["probe_round_trip_ms"] = (received - sent_at) * 1000
            self.sleeper(.002)
        if expected or self.clock_offset is None:
            raise RuntimeError("Native 无触点探测未取得设备执行回执")
        self.prepared = True
        self.report["device_clock_offset_s"] = self.clock_offset
        self.report["touch_surface"] = {"max_x": self.device.max_x, "max_y": self.device.max_y,
                                        "rotation": self.rotation}

    def _check_receipt_clock(self, event, published, received):
        # 宿主发送至收到回执的时长是设备命令耗时的上界，允许两端计时精度差异。
        start, end, cost = event["start_ms"], event["end_ms"], event["cost_ms"]
        elapsed = (received - published) * 1000
        if (all(map(math.isfinite, (start, end, cost, elapsed))) and elapsed >= 0 and end >= start
                and 0 <= cost <= elapsed + 50 and abs(end - start - cost) <= 1
                and (self.last_guest_end is None or start >= self.last_guest_end - 1)
                and end / 1000 + self.clock_offset <= received + .050):
            self.last_guest_end = end
            return
        # 保留动作、释放回执及已发布的相位，只停止使用可疑时钟学习新成本和投票。
        self.clock_invalid = True
        self.compiler.cancel_recovery()
        self.calibrator.reset()
        self.report["wait_recovery"]["clock_rejection"] = {
            "chunk": self.report["calibration_chunks"], "command": event["command"],
            "host_elapsed_ms": elapsed, "cost_ms": cost}
        if self.tap_feedback is not None:
            self.invalidate_tap_feedback()
            self.tap_feedback.report.update(effective=False, status="invalid_receipt_clock")
        if self.visual_clock is not None:
            self.visual_clock.disable("invalid_receipt_clock")

    def _estimate_wait(self, measured):
        values = np.asarray(self.wait_costs)
        if len(values) >= 8:
            middle = float(np.median(values))
            limit = max(.20, 4 * float(np.median(np.abs(values - middle))))
            measured.wait_ms = float(np.clip(values, middle - limit, middle + limit).mean())
        if not self.wait_recovery:
            return
        # 突发等待只按实际发生次数计入残差。早期样本不足或正常与异常成本混杂时沿用稳定值。
        base = self.offsets.wait_ms
        if ((len(values) < 8 and self.slow_waits)
                or (len(values) == 64 and measured.wait_ms > max(2., base + 1.)
                    and np.count_nonzero(values >= max(8., base * 3)) >= 4
                    and np.count_nonzero(values <= base + .5) >= 16)):
            measured.wait_ms = base
            self.report["wait_recovery"]["held_estimates"] += 1

    def _observe(self):
        self.cursor, records = self.device.log_records_since(self.cursor)
        for line, received_s in records:
            event = native_engine.parse_minitouch_log(line)
            if event is None:
                continue
            if not self.expected:
                raise RuntimeError("Native 收到本轮脚本以外的设备回执")
            expected = self.expected.popleft()
            command = event["command"].strip()
            if command != expected["command"]:
                raise RuntimeError(f"Native 设备回执顺序不匹配：预期 {expected['command']!r}，实际 {command!r}")
            if (self.wait_recovery or self.visual_clock is not None) and not self.clock_invalid:
                self._check_receipt_clock(event, expected["published"], received_s)
            if not self.clock_invalid:
                self.calibrator.observe(event)
                if command.startswith("w "):
                    cost = event["cost_ms"] - int(command.split()[1])
                    self.wait_costs.append(cost)
                    if self.wait_recovery:
                        self.wait_overrun += cost - expected["used"].wait_ms
                        if cost - expected["used"].wait_ms >= 8:
                            self.slow_waits += 1
            if expected["receipt"] is not None:
                self.pending_receipts.append(expected["receipt"])
                contact = int(command.split()[1])
                if command.startswith("d "):
                    self.active.add(contact)
                if command.startswith("u "):
                    self.active.discard(contact)
            if command == "c":
                actual = event["end_ms"] / 1000 + self.clock_offset
                if self.tap_feedback is not None and self.tap_feedback.report.get("effective", True):
                    try:
                        for receipt in self.pending_receipts:
                            self.tap_feedback.receipt(receipt, actual, received_s,
                                self.report.get("probe_round_trip_ms", math.inf) <= 60,
                                self.report.get("probe_round_trip_ms", math.inf) / 2000)
                            if self.report["game_phase_applications"]:
                                application = self.report["game_phase_applications"][-1]
                                if application["first_action_index"] == receipt["index"]:
                                    application.update(status="executed", executed_at_s=actual, received_at_s=received_s)
                    except Exception as error:
                        self.invalidate_tap_feedback("receipt_error")
                        self.tap_feedback.report.update(status="unavailable", effective=False, error=str(error))
                self.report["executed_actions"] += len(self.pending_receipts)
                self.drift.extend((actual - receipt["time"]) * 1000 for receipt in self.pending_receipts)
                if self.capture_feedback_receipts:
                    self.planned_drift.extend((actual - receipt.get("planned_time", receipt["time"])) * 1000
                                              for receipt in self.pending_receipts)
                    metadata = self.report["native_touch_receipts"]
                    for receipt in self.pending_receipts:
                        if len(self.action_receipts) < self.action_receipt_capacity:
                            self.action_receipts.append({"index": receipt["index"],
                                "planned_target_relative_s": receipt.get("planned_time", receipt["time"]) - self.playback_epoch,
                                "effective_target_relative_s": receipt["time"] - self.playback_epoch,
                                "game_phase_correction_ms": receipt.get("game_phase_correction_ms", 0.),
                                "actual_barrier_relative_s": actual - self.playback_epoch,
                                "execution_drift_ms": (actual - receipt["time"]) * 1000})
                        else:
                            metadata["truncated"] = True
                            metadata["dropped_actions"] += 1
                    metadata["captured_actions"] = len(self.action_receipts)
                self.pending_receipts.clear()
            if expected["last"]:
                if self.clock_invalid:
                    continue
                samples = self.report["device_clock_samples"]
                if len(samples) < 4096:
                    mapped_end = event["end_ms"] / 1000 + self.clock_offset
                    samples.append({"chunk": self.report["calibration_chunks"], "guest_end_ms": event["end_ms"],
                                    "fixed_clock_offset_s": self.clock_offset, "mapped_end_s": mapped_end,
                                    "received_s": received_s, "processed_s": self.clock(),
                                    "receive_minus_mapped_end_ms": (received_s - mapped_end) * 1000})
                else:
                    self.report["device_clock_samples_dropped"] = self.report.get("device_clock_samples_dropped", 0) + 1
                used = expected["used"]
                measured = self.calibrator.offsets
                counts = self.calibrator.sample_counts
                for field in OFFSET_FIELDS:
                    if counts[field.removesuffix("_ms")] <= 0:
                        setattr(measured, field, getattr(self.offsets, field))
                if counts["wait"] > 0:
                    self._estimate_wait(measured)
                # 只修改未来未编译的窗口；回执延迟不是游戏 FAST/LATE，不能改本局触控偏移。
                correction = self.calibrator.correction_ms(used)
                self.compiler.add_residual_ms(correction)
                if self.wait_recovery:
                    confirmed = min(self.wait_overrun, correction)
                    # 区分单次严重卡顿与连续慢等待，避免密集谱上普通的小误差累加就触发。
                    if confirmed >= 20 and (self.slow_waits >= 4 or (self.slow_waits and confirmed >= 40)):
                        self.compiler.confirm_wait_overrun(confirmed)
                        stats = self.report["wait_recovery"]
                        stats["bursts"] += 1
                        stats["peak_ms"] = max(stats.get("peak_ms", 0.), confirmed)
                    self.wait_overrun = 0.
                    self.slow_waits = 0
                self.offsets = measured
                self.compiler.set_offsets(measured)
                self.calibrator.reset()
                self.report["calibration_chunks"] += 1
                self.report["latency_offsets"] = offsets_to_dict(measured)

    def observe_tap_feedback(self, evidence, requested_at, completed_at, *, frame=None):
        if self.tap_feedback is None or not self.tap_feedback.report.get("effective", True):
            return None
        try:
            now = self.clock()
            if not -.005 <= now - completed_at <= .150:
                self.invalidate_tap_feedback("stale_completion")
                return None
            # 回调只登记画面；正常回执循环成功后再归属，避免可选识别异常吞掉输入故障。
            if self.tap_feedback_observation is not None:
                self.invalidate_tap_feedback("unconsumed_frame")
            self.tap_feedback_observation = (dict(evidence), requested_at, completed_at, frame)
        except Exception as error:
            self.invalidate_tap_feedback("observation_error")
            self.tap_feedback.report["error"] = str(error)
            return None

    def invalidate_tap_feedback(self, reason="invalidated"):
        self.tap_feedback_observation = None
        if self.tap_feedback is not None:
            self.tap_feedback.invalidate(reason)
        if self.visual_clock is not None:
            self.visual_clock.invalidate(reason)

    def _disable_visual_clock(self, error):
        self.visual_clock.disable("unavailable")
        self.visual_clock.report["error"] = str(error)

    def _consume_tap_feedback_observation(self):
        pending, self.tap_feedback_observation = self.tap_feedback_observation, None
        if pending is None or not self.tap_feedback.report.get("effective", True):
            return
        try:
            if not -.005 <= self.clock() - pending[2] <= .150:
                self.invalidate_tap_feedback("stale_completion")
                return
            evidence, request, completed, frame = pending
            vote = self.tap_feedback.observe(evidence, request, completed)
        except Exception as error:
            self.invalidate_tap_feedback("observation_error")
            self.tap_feedback.report["error"] = str(error)
            return
        visual = self.visual_clock
        if visual is not None and visual.report["effective"]:
            try:
                if frame is None or vote in {"stale_or_slow_frame", "untrusted_clock", "waiting_for_execution"}:
                    visual.invalidate("missing_or_stale_frame")
                else:
                    visual.observe(frame, request, completed, vote)
                    if self.clock() - completed > .150:
                        visual.invalidate("slow_match")
            except Exception as error:
                self._disable_visual_clock(error)

    def _update_tap_feedback(self):
        feedback = self.tap_feedback
        if feedback is None or not feedback.report.get("effective", True) or feedback.waiting_phase is not None:
            return
        visual = self.visual_clock
        if feedback.pending is None and (visual is None or visual.pending is None):
            return
        now = self.clock()
        if visual is not None and visual.pending is not None:
            try:
                phase = visual.proposal(now, self.timeline.sent)
                if phase is not None:
                    if not self.timeline.try_set_visual_clock_phase(phase, now, self.report["executed_actions"]):
                        return phase - feedback.visual_phase_ms
                    visual.applied(now)
                    self._phase_changed("visual-clock")
                    return
            except Exception as error:
                self._disable_visual_clock(error)
        if feedback.pending is None:
            return
        try:
            if now - feedback.pending["at"] > 10:
                feedback.invalidate("proposal_expired")
                return
            phase = feedback.pending["phase_ms"]
            if abs(phase + feedback.visual_phase_ms) > 200:
                feedback.invalidate("shared_phase_limit")
                return
            if self.timeline.try_set_tap_feedback_phase(phase, now, self.report["executed_actions"]):
                feedback.applied(phase, now)
                if visual is not None:
                    visual.invalidate("tap_feedback_applied")
                self._phase_changed("tap-feedback")
            elif (self.rapid_feedback and now - feedback.pending["at"] <= 1.5
                  and now - feedback.pending["evidence"][0]["completed_at_s"] <= 5):
                return phase - feedback.phase_ms
        except Exception as error:
            self.invalidate_tap_feedback("application_error")
            feedback.report.update(status="unavailable", effective=False, error=str(error))

    def _phase_changed(self, source):
        self.game_phase_reason = source
        self.game_phase_correction_ms = self.tap_feedback.total_phase_ms
        self.report["game_phase_correction_ms"] = self.game_phase_correction_ms

    def _record_game_phase_application(self, chunk):
        phase = float(chunk.get("game_phase_correction_ms", 0))
        if phase != self.published_game_phase_ms:
            if self.pending_game_phase_application is not None:
                self.pending_game_phase_application["status"] = "superseded-before-action"
            application = {"old_ms": self.published_game_phase_ms, "new_ms": phase,
                           "window_sequence": chunk["sequence"], "effective_after_s": chunk["start"],
                           "published_at_s": self.clock(), "first_action_index": None,
                           "first_action_time_s": None, "first_action_planned_time_s": None,
                           "first_action_effective_correction_ms": None, "status": "waiting-for-action",
                           "reason": self.game_phase_reason}
            self.report["game_phase_applications"].append(application)
            self.pending_game_phase_application = application
            self.published_game_phase_ms = phase
        if self.pending_game_phase_application is not None and chunk["events"]:
            first = chunk["events"][0]
            self.pending_game_phase_application.update(first_action_index=first["index"],
                first_action_time_s=first["time"], first_action_planned_time_s=first["planned_time"],
                first_action_effective_correction_ms=first["game_phase_correction_ms"],
                status="published")
            self.pending_game_phase_application = None

    def play(self, epoch: float, offset_ms: int):
        if not self.prepared:
            raise RuntimeError("Native 尚未在准备页完成连接")
        if self.timeline is None:
            raise RuntimeError("Native 尚未绑定已确认的谱面")
        self._plan_frozen = True
        started_at = self.clock()
        try:
            self.timeline.start(epoch, started_at, offset_ms)
        except RuntimeError as error:
            # 保留 Native 原拒绝与时刻，不放宽 20 ms 门槛，也不把零派发拒绝当作演奏中的故障。
            self.report["startup_rejection"] = {"reason": str(error), "checked_at_s": started_at,
                "first_target_s": float(epoch + self.events[0].time + offset_ms / 1000),
                "sent_actions": self.report["sent_actions"], "executed_actions": self.report["executed_actions"]}
            raise NativeStartupRejected(str(error)) from error
        if self.async_observation is not None:
            self.async_observation.start()
        self.playback_epoch = epoch
        if self.tap_feedback is not None:
            self.tap_feedback.start(epoch, offset_ms)
        if self.visual_clock is not None:
            try:
                self.visual_clock.start(self.visual_anchor or {}, epoch)
                if self.visual_clock.report["effective"]:
                    self.report["game_phase_feedback_source"] = "tap_feedback+visual_clock"
            except Exception as error:
                self._disable_visual_clock(error)
        self.report.update(playback_epoch_s=epoch, frozen_timing_offset_ms=offset_ms)
        final_sent = False
        queued_until = self.clock()
        deadline = epoch + self.events[-1].time + offset_ms / 1000 + 5
        while not final_sent or self.expected:
            self.check_stop()
            self._observe()
            self._consume_tap_feedback_observation()
            if self.clock() > deadline:
                raise RuntimeError("Native 最后一块未取得完整执行回执")
            chunk = None
            if not final_sent:
                delta = self._update_tap_feedback()
                chunk = (self.timeline.next_for_feedback(self.clock(), delta) if delta
                         else self.timeline.next(self.clock()))
                if chunk is not None:
                    script = self.compiler.compile(chunk, self.device.max_x, self.device.max_y, self.rotation)
                    lines = script["lines"]
                    receipts = {value["line"]: value for value in script["receipts"]}
                    used = offsets_from_dict(offsets_to_dict(self.offsets))
                    published = self.clock()
                    self.expected.extend({"command": line, "receipt": receipts.get(index),
                                          "last": index == len(lines) - 1, "used": used, "published": published}
                                         for index, line in enumerate(lines))
                    self.device.publish("\n".join(lines) + "\n")
                    if self.wait_recovery:
                        self.report["wait_recovery"]["extra_recovered_ms"] += script["extra_recovered_ms"]
                    self._record_game_phase_application(chunk)
                    if self.tap_feedback is not None:
                        self.tap_feedback.published(chunk)
                    final_sent = chunk["final"]
                    queued_until = chunk["end"]
                    deadline = max(deadline, queued_until + 5)
                    self.report["chunks"] += 1
                    self.report["sent_actions"] = self.timeline.sent
            sent = self.timeline.sent
            # 补足队列后才采样；保留至少 150 ms 供回执处理和下一窗口发布，耗时变大时推迟采样。
            headroom = max(.42, (self.observation_budget or 0) + .15)
            if self.async_observation is not None and sent < len(self.events):
                self.check_stop()
                self.async_observation.step(allow_callback=queued_until - self.clock() >= headroom)
            elif (self.async_observation is None and self.idle_observer is not None and sent < len(self.events)
                    and self.clock() - self.last_observation >= self.observation_interval):
                observation = self.report["observation"]
                if queued_until - self.clock() >= headroom:
                    observed_at = self.clock()
                    try:
                        self.idle_observer()
                    finally:
                        self.last_observation = self.clock()
                        cost = self.last_observation - observed_at
                        observation["samples"] += 1
                        observation["max_cost_ms"] = max(observation["max_cost_ms"], cost * 1000)
                        if self.observation_budget is not None:
                            self.observation_budget = max(self.observation_budget, cost)
                            observation["minimum_headroom_ms"] = max(.42, self.observation_budget + .15) * 1000
                elif chunk is not None:
                    observation["deferred_windows"] += 1
            self.sleeper(.002)
        if self.report["executed_actions"] != len(self.events) or self.active:
            raise RuntimeError("Native 执行动作或触点收尾不完整")
        if self.async_observation is not None:
            self.async_observation.close()
        self.record_execution_metrics()
        return self.report

    def record_execution_metrics(self):
        self.report["queue_underflows"] = self.timeline.underflows if self.timeline is not None else 0
        if self.drift:
            self.report.update({"execution_drift_ms_p50": float(np.percentile(self.drift, 50)),
                                "execution_drift_ms_p95": float(np.percentile(self.drift, 95)),
                                "execution_drift_ms_max_abs": max(map(abs, self.drift))})
        if self.planned_drift:
            self.report.update({"planned_execution_drift_ms_p50": float(np.percentile(self.planned_drift, 50)),
                                "planned_execution_drift_ms_p95": float(np.percentile(self.planned_drift, 95)),
                                "planned_execution_drift_ms_max_abs": max(map(abs, self.planned_drift))})

    def close(self):
        self._plan_frozen = True
        if self.async_observation is not None:
            self.async_observation.close()
        # 生命保护和取消同样需要保留停止前的调度证据，不能只在完整结算时记录。
        self.record_execution_metrics()
        released = self.device.stop()
        self.report["release_confirmed"] = released
        self.report["release"] = self.device.release_diagnostics
        diagnostics = getattr(self.device, "jlog_io_diagnostics", None)
        if isinstance(diagnostics, dict):
            self.report["jlog_io"] = diagnostics
            if diagnostics.get("warnings"):
                self.report.setdefault("warnings", []).append("Native jlog 诊断写盘不完整：" + ", ".join(diagnostics["warnings"]))
        if not released:
            if self.capture_feedback_receipts:
                self.report["native_touch_receipts"]["status"] = "release-unconfirmed"
            raise RuntimeError(f"Native 触点释放未确认：{self.device.last_release_error}")
        if self.capture_feedback_receipts:
            metadata = self.report["native_touch_receipts"]
            from .diagnostics import enabled
            if not enabled():
                metadata["status"] = "disabled"
                return
            try:
                # 逐动作目标和真实回执只在本轮释放确认后落盘，不占用演奏队列的发布余量。
                self.directory.mkdir(parents=True, exist_ok=True)
                with Path(metadata["path"]).open("w", encoding="utf-8", newline="\n") as stream:
                    for receipt in self.action_receipts:
                        stream.write(json.dumps(receipt, ensure_ascii=False, allow_nan=False) + "\n")
                metadata["status"] = "written"
            except (OSError, TypeError, ValueError) as error:
                metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
