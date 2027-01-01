from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import deque
import math


class TapFeedback:
    """仅把有唯一普通单键归属的新鲜判定交给未来队列。"""

    def __init__(self, chart, events, initial_step_ms):
        if isinstance(initial_step_ms, bool) or not isinstance(initial_step_ms, int) or not 30 <= initial_step_ms <= 45:
            raise ValueError("判定反馈首次步长须为30至45的整数")
        self.initial_step_ms = initial_step_ms
        self.events = events
        self.eligible = {}
        self.eligible_up = {}
        gestures = tuple(chart.gestures)
        # 长条中间节点也可能产生判定；缺乏画面渲染时钟时只能保守拒绝近邻。
        self.judgements = sorted(point.time for gesture in gestures for point in gesture.points)
        starts = sorted(gesture.start for gesture in gestures)
        ends = sorted(gesture.end for gesture in gestures)
        touch_starts = sorted(event.time for event in events if event.kind == "down")
        touch_ends = sorted(event.time for event in events if event.kind == "up")
        next_contact = {}
        following_by_index = {}
        following_index = {}
        for index in range(len(events) - 1, -1, -1):
            following_index[index] = next_contact.get(events[index].contact)
            following_by_index[index] = (None if following_index[index] is None else events[following_index[index]])
            next_contact[events[index].contact] = index
        downs = {}
        for index, event in enumerate(events):
            if event.kind == "down":
                downs.setdefault(round(event.time, 8), []).append(index)
        for gesture in gestures:
            if gesture.kind != "tap" or gesture.flick or len(gesture.points) != 1:
                continue
            point = gesture.points[0]
            matches = downs.get(round(gesture.start, 8), [])
            if len(matches) != 1:
                continue
            index = matches[0]
            event = events[index]
            if abs(event.x - round(point.x)) > 1:
                continue
            if bisect_right(starts, gesture.start + .001) - bisect_left(ends, gesture.start - .001) != 1:
                continue
            following = following_by_index[index]
            if following is None or following.kind != "up" or not 0 < following.time - event.time <= .080:
                continue
            if bisect_left(touch_starts, following.time + .001) - bisect_right(touch_ends, event.time - .001) != 1:
                continue
            self.eligible[index] = gesture.start
            self.eligible_up[index] = following_index[index]
        self.receipts = deque(maxlen=1024)
        self.all_receipts = deque(maxlen=2048)
        self.last_receipt = None
        self.clock_uncertainty_s = 0.
        self.seen_indices = set()
        self.seen_signatures = deque(maxlen=1024)
        self.votes = []
        self.direction = None
        self.pending = None
        self.waiting_index = None
        self.waiting_phase = None
        self.waiting_application = None
        self.effect_at = -math.inf
        self.first_effective = False
        self.phase_ms = 0.
        self.visual_phase_ms = 0.
        self.epoch = None
        self.last_request = -math.inf
        self.minimum_vote_index = 0
        self.last_candidate = None
        self.report = {"version": 1, "enabled": True, "effective": True, "status": "observing", "initial_step_ms": initial_step_ms,
                       "subsequent_step_ms": 30, "limit_ms": 60, "evidence_window_s": 10,
                       "correction_ms": 0., "eligible_taps": len(self.eligible), "observations": [],
                       "applications": [], "dropped_observations": 0}

    def start(self, epoch, offset_ms):
        self.epoch = epoch + offset_ms / 1000

    @property
    def total_phase_ms(self):
        return self.phase_ms + self.visual_phase_ms

    def invalidate(self, reason="invalidated"):
        self.votes.clear()
        self.direction = None
        self.pending = None
        self.report["last_rejection"] = reason

    def receipt(self, receipt, actual, received, clock_trusted, clock_uncertainty_s=0.):
        index = receipt["index"]
        self.clock_uncertainty_s = clock_uncertainty_s
        self.report["clock_uncertainty_ms"] = clock_uncertainty_s * 1000
        if self.waiting_phase is not None and self.waiting_index == index:
            if self.waiting_application.get("source") != "visual_clock":
                self.first_effective = True
            self.waiting_index = self.waiting_phase = None
            self.minimum_vote_index = index
            self.effect_at = actual
            self.waiting_application.update(status="executed", executed_at_s=actual, received_at_s=received)
            self.waiting_application = None
            if self.report["effective"]:
                self.report["status"] = "observing"
            self.votes.clear()
        trusted = (clock_trusted and math.isfinite(actual) and math.isfinite(received)
                       and math.isfinite(clock_uncertainty_s) and 0 <= clock_uncertainty_s <= .030
                       and -.005 <= received - actual <= .150
                       and abs(actual - receipt["time"]) <= .080)
        self.all_receipts.append((index, actual, trusted))
        self.last_receipt = (actual - receipt["time"], received - actual, trusted)
        if self.events[index].kind == "down":
            self.receipts.append((index, actual, trusted, received))

    def published(self, chunk):
        if self.waiting_phase is not None and self.waiting_index is None and chunk["events"]:
            first = chunk["events"][0]
            if abs(first["game_phase_correction_ms"] - self.waiting_phase) <= 1e-6:
                self.waiting_index = first["index"]
                self.waiting_application.update(first_action_index=first["index"],
                    first_action_time_s=first["time"], first_action_planned_time_s=first.get("planned_time"),
                    published_phase_ms=first["game_phase_correction_ms"], status="waiting-for-execution")

    def applied(self, new_phase, now, *, visual_application=None):
        # 两种来源共享一个在途动作。观察到首条改时动作的提交回执前，两侧都不能继续积票。
        if visual_application is None:
            self.waiting_application = {"old_ms": self.phase_ms, "new_ms": new_phase,
                "applied_at_s": now, "status": "waiting-for-publication", "first_action_index": None,
                "evidence": list(self.pending["evidence"]) if self.pending is not None else []}
            self.report["applications"].append(self.waiting_application)
            self.phase_ms = new_phase
            self.report["correction_ms"] = new_phase
        else:
            self.waiting_application = visual_application
            self.visual_phase_ms = new_phase
        self.waiting_phase = self.total_phase_ms
        self.pending = None
        self.direction = None
        self.votes.clear()
        self.report["status"] = "waiting-for-execution"

    def observe(self, evidence, requested_at, completed_at):
        self.last_candidate = None
        reason = self._observe(evidence, requested_at, completed_at)
        row = {"requested_at_s": requested_at, "completed_at_s": completed_at, "reason": reason,
               "votes": len(self.votes), "correction_ms": self.phase_ms,
               "direction": evidence.get("direction"), "judgement": evidence.get("judgement"),
               "action_index": self.last_candidate, "combo_signature": evidence.get("combo_signature")}
        if len(self.report["observations"]) < 512:
            self.report["observations"].append(row)
        else:
            self.report["dropped_observations"] += 1
        return reason

    def _observe(self, evidence, requested_at, completed_at):
        if (not all(math.isfinite(value) for value in (requested_at, completed_at))
                or requested_at <= self.last_request or not 0 <= completed_at - requested_at <= .150):
            self.invalidate("stale_or_slow_frame")
            return "stale_or_slow_frame"
        self.last_request = requested_at
        if not math.isfinite(self.clock_uncertainty_s) or not 0 <= self.clock_uncertainty_s <= .030:
            self.invalidate("untrusted_clock")
            return "untrusted_clock"
        if self.waiting_phase is not None or requested_at < self.effect_at:
            return "waiting_for_execution"
        if self.pending is not None and completed_at - self.pending["at"] > 10:
            self.invalidate("proposal_expired")
        signature = evidence.get("combo_signature")
        direction = evidence.get("direction")
        if evidence.get("reason") in {"great_unconfirmed", "direction_unconfirmed", "combo_unconfirmed"}:
            return "unknown_no_vote"
        perfect = evidence.get("reason") == "perfect_confirmed" and evidence.get("judgement") == "perfect"
        if not perfect and (evidence.get("reason") != "confirmed" or evidence.get("judgement") != "great"
                or direction not in {"fast", "late"} or not signature):
            self.invalidate("unknown_or_not_great")
            return "unknown_or_not_great"
        uncertainty = self.clock_uncertainty_s
        candidates = [row for row in self.receipts if .025 + uncertainty <= requested_at - row[1] <= .280 - uncertainty]
        if len(candidates) != 1 or candidates[0][0] not in self.eligible or self.epoch is None:
            return "ambiguous_or_untrusted_commit"
        if not candidates[0][2]:
            self.invalidate("untrusted_commit")
            return "ambiguous_or_untrusted_commit"
        index, actual, _, _ = candidates[0]
        self.last_candidate = index
        if index < self.minimum_vote_index:
            return "before_effective_boundary"
        if index in self.seen_indices:
            self.invalidate("duplicate_tap")
            return "duplicate_tap"
        # 以真实执行回执覆盖截图前沿和整个采集区间，不能只按谱面目标排除后继。
        # 普通键自身抬起不产生新判定；其它触控（含滑动与长条尾）一律保守视作竞争。
        exempt = {index, self.eligible_up[index]}
        if any(other_index not in exempt and actual - .100 - uncertainty <= other_actual <= completed_at + uncertainty
               for other_index, other_actual, _ in self.all_receipts):
            return "competing_actual_commit"
        target = self.eligible[index]
        relative_start = actual - self.epoch - self.total_phase_ms / 1000 - .100 - uncertainty
        relative_end = completed_at - self.epoch - self.total_phase_ms / 1000 + .060 + uncertainty
        nearby = self.judgements[bisect_left(self.judgements, relative_start):bisect_right(self.judgements, relative_end)]
        if len(nearby) != 1 or abs(nearby[0] - target) > 1e-6:
            return "competing_judgement"
        if signature and signature in self.seen_signatures:
            self.invalidate("duplicate_combo")
            return "duplicate_combo"
        self.seen_indices.add(index)
        if signature:
            self.seen_signatures.append(signature)
        if perfect:
            self.invalidate("perfect")
            return "perfect"
        if self.pending is not None:
            if direction != self.pending["direction"]:
                self.invalidate("reverse_direction")
                return "reverse_direction"
            return "waiting_for_safe_gap"
        self.votes = [row for row in self.votes if completed_at - row["completed_at_s"] <= 10]
        if direction != self.direction:
            self.votes.clear()
        self.direction = direction
        self.votes.append({"completed_at_s": completed_at, "action_index": index,
            "combo_signature": signature, "direction": direction, "actual_commit_s": actual})
        if len(self.votes) < 3:
            return "vote"
        step = 30 if self.first_effective else self.initial_step_ms
        phase = max(-60., min(60., self.phase_ms + (step if direction == "fast" else -step)))
        votes = list(self.votes)
        self.votes.clear()
        if phase == self.phase_ms:
            return "correction_limit"
        self.pending = {"phase_ms": phase, "at": completed_at, "direction": direction, "evidence": votes}
        return "proposed"
