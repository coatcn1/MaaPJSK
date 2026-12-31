"""从已取得的演奏保护帧测量谱面时间，和首音定位、设备耗时补偿分别计量。"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, deque
from dataclasses import dataclass
import math
from statistics import median

import cv2
import numpy as np

from .chart_player import _ordinary_gold_tap


@dataclass(frozen=True, slots=True)
class ClockMatch:
    lag_ms: float
    spread_ms: float
    notes: tuple[int, ...]
    lanes: int
    depths: int
    span_px: float
    span_s: float = 0.

    @property
    def strong(self):
        # 远处音符的投影距离较短，须有更多轨道、独立时刻和更小残差才可用时间跨度补证。
        far = (self.span_px >= 80 and self.span_s >= .240 and self.lanes >= 4
               and self.depths >= 4 and self.spread_ms <= 10)
        return (len(self.notes) >= 4 and self.lanes >= 3 and self.depths >= 3
                and (self.span_px >= 100 or far) and self.spread_ms <= 18)


_CORE = np.ones((3, 25), np.uint8)


def _heads(frame, *, gold=False):
    # 按投影还原宽高，排除判定文字、轨道线和残缺横条。金键单独检色，不能与普通键互借来源。
    left, top = 100, 75
    roi = frame[top:555, left:1180]
    mask = (cv2.inRange(roi, (180, 239, 246), (253, 255, 255)) if gold else
            cv2.inRange(roi, (215, 190, 180), (255, 254, 254)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _CORE)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 160:
        return ()
    heads = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + w >= mask.shape[1] or y + h >= mask.shape[0]:
            continue
        cy = top + y + h / 2
        scale = 600 / (cy + 30)
        if not (100 <= cy <= 525 and 32 <= h * scale <= 49 and 110 <= w * scale <= 600):
            continue
        cx = 640 + (left + x + w / 2 - 640) * scale
        if not 135 < cx < 1145 or cv2.contourArea(contour) < .72 * w * h:
            continue
        colors = []
        for col in (x + w // 3, x + w // 2, x + w * 2 // 3):
            blue, green, red = map(int, roi[y + h // 2, col])
            if gold:
                if blue + 15 <= min(green, red):
                    colors.append("gold")
            elif blue >= green and blue >= red + 5:
                colors.append("tap")
            elif green >= blue + 6 and green >= red + 14:
                colors.append("slide")
        if len(colors) >= 2 and len(set(colors)) == 1:
            heads.append((cx, cy, w * scale, colors[0]))
    return tuple(sorted(heads)) if len(heads) <= 32 else ()


class ClockMatcher:
    def __init__(self, chart):
        # 绑定本局已校验的源谱。尾键、TRACE、滑键和移动节点不能借用普通头的身份。
        self.notes = []
        for i, g in enumerate(chart.gestures):
            point = g.points[0]
            if _ordinary_gold_tap(g):
                kind = "gold"
            elif g.kind in {"tap", "slide"} and not g.critical and not g.flick and point.kind == 1:
                kind = g.kind
            else:
                continue
            self.notes.append((g.start, i, point.x, point.width, kind))
        self.notes.sort()
        self.times = [row[0] for row in self.notes]
        self.gold_times = [row[0] for row in self.notes if row[-1] == "gold"]
        self.rate = None
        self.last_heads = None
        self.opening_reference = False
        self.projection_shift_ms = None

    @staticmethod
    def _tail_projection(samples, hit, rate):
        # 横芯刚进入视野时可能被遮挡。只允许剔除开头的极少数点，绝不改写首音或手动偏移。
        for trim in range(1, min(3, len(samples) - 14) + 1):
            tail = samples[trim:]
            if tail[-1][0] - tail[0][0] < .65 or tail[-1][1] - tail[0][1] < 100:
                break
            times, heights = zip(*tail)
            if any(b <= a for a, b in zip(times, times[1:])) or any(not 0 < y < 570 for y in heights):
                return None
            x = np.asarray(times) - hit
            slope, intercept = np.polyfit(x, np.log((np.asarray(heights) + 30) / 600), 1)
            if not .92 * rate <= slope <= 1.08 * rate:
                continue
            predicted = 600 * np.exp(slope * x + intercept) - 30
            shift = -1000 * intercept / slope
            if np.max(np.abs(predicted - heights)) <= 3 and 30 <= abs(shift) <= 90:
                return float(slope), float(shift)
        return None

    def start(self, anchor, epoch):
        fit = anchor.get("fit") or {}
        rate = anchor.get("trajectory_rate")
        if (anchor.get("capture_clock") != "request_start" or anchor.get("epoch") != epoch
                or not math.isfinite(epoch) or fit.get("model") != "perspective"
                or fit.get("sample_count", 0) < 8 or not 0 <= fit.get("residual_pixels", math.inf) <= 10
                or not .3 <= fit.get("window_seconds", 0) <= 5 or type(rate) not in (int, float)
                or not .5 <= rate <= 10 or not self.notes):
            return False
        self.rate = rate
        # 首音拟合会返回 NumPy 标量。只转换视觉匹配器的时间基准，避免比较结果以 numpy.bool_ 进入报告。
        self.epoch = float(epoch)
        # 若开演后就发生偏移，可能没有两张中性帧。只有原始长轨迹也能还原已锁定首音时才允许备用基准。
        samples = anchor.get("samples") or ()
        if fit["residual_pixels"] > 6:
            hit = epoch + anchor["first_note_time"]
            if fit["sample_count"] < 15 or abs(fit["first_hit"] - hit) > .004:
                return False
            result = self._tail_projection(samples, hit, rate)
            if result is None:
                return False
            self.rate, self.projection_shift_ms = result
            self.opening_reference = True
            return True
        if (len(samples) >= 14 and fit["sample_count"] >= 14 and fit["residual_pixels"] <= 3
                and fit["window_seconds"] >= .65 and samples[-1][0] - samples[0][0] >= .65):
            hit = epoch + anchor["first_note_time"]
            errors = [abs(t + math.log(600 / (y + 30)) / rate - hit) for t, y in samples]
            self.opening_reference = (abs(fit["first_hit"] - hit) <= .004 and median(errors) <= .015
                                      and all(error <= .045 for error in errors))
        return True

    def match(self, frame, request):
        if frame.shape != (720, 1280, 3) or frame.dtype != np.uint8:
            return None, "unsupported_frame"
        heads = _heads(frame)
        elapsed = request - self.epoch
        gold = bisect_left(self.gold_times, elapsed - .32)
        if gold < len(self.gold_times) and self.gold_times[gold] <= elapsed + .32 + math.log(600 / 130) / self.rate:
            heads += _heads(frame, gold=True)
        duplicate = heads == self.last_heads
        self.last_heads = heads
        if len(heads) < 3:
            return None, "insufficient_heads"
        if duplicate:
            return None, "duplicate_heads"
        pairs = []
        for i, (cx, cy, width, kind) in enumerate(heads):
            # 画面中的音符属于原谱时间，手动输入偏移不属于下落时钟。
            predicted = request - self.epoch + math.log(600 / (cy + 30)) / self.rate
            lo = bisect_left(self.times, predicted - .320)
            hi = bisect_right(self.times, predicted + .320)
            if hi - lo > 64:
                return None, "crowded_chart"
            for when, note_id, x, lanes, note_kind in self.notes[lo:hi]:
                if (kind == note_kind and abs(cx - x) <= 25
                        and abs(width - (lanes * 1000 / 12 - 12)) <= 32):
                    pairs.append(((predicted - when) * 1000, i, note_id, x, when, cy, kind))
        return self._unique_cluster(pairs)

    @staticmethod
    def _unique_cluster(pairs):
        # 每个可见头和谱面音符都只能匹配一次。周期串有同样可信的另一组解时不偏爱零点附近。
        if not 3 <= len(pairs) <= 96:
            return None, "insufficient_or_crowded_pairs"
        candidates = []
        for center, *_ in pairs:
            near = [p for p in pairs if abs(p[0] - center) <= 16]
            by_head = Counter(p[1] for p in near)
            by_note = Counter(p[2] for p in near)
            group = [p for p in near if by_head[p[1]] == by_note[p[2]] == 1]
            if len(group) < 2:
                continue
            # 绿色尾部也有横条，不能单靠一串长条推断时钟。
            if len(group) >= 3 and sum(p[6] in {"tap", "gold"} for p in group) < 2:
                continue
            offsets, _, indices, lanes, times, depths, _ = zip(*group)
            spread = max(offsets) - min(offsets)
            if spread <= 24:
                candidates.append(ClockMatch(median(offsets), spread, tuple(sorted(indices)),
                                             len(set(lanes)), len(set(times)), max(depths) - min(depths),
                                             max(times) - min(times)))
        if not candidates:
            return None, "no_unique_group"
        best = max(candidates, key=lambda g: (len(g.notes), g.depths, g.lanes, -g.spread_ms))
        if len(best.notes) < 3 or best.lanes < 2 or best.depths < 2 or best.span_px < 80:
            return None, "insufficient_geometry"
        if abs(best.lag_ms) > 220:
            return None, "outside_range"
        if any(abs(c.lag_ms - best.lag_ms) > 32 and len(c.notes) >= len(best.notes) - 1
               for c in candidates):
            return None, "ambiguous_pattern"
        return best, "matched"


class VisualClock:
    """每局独立的视觉测量。等设备追赶结束，再在实际回执约束下提交剩余偏移。"""

    def __init__(self, chart, feedback):
        self.matcher = ClockMatcher(chart)
        self.feedback = feedback
        self.report = {"enabled": True, "version": 1, "effective": False, "status": "awaiting_anchor",
                       "observations": [], "dropped_observations": 0, "applications": [],
                       "correction_ms": 0., "baseline_ms": None}
        self.origin = []
        self.origin_locked = False
        self.covered_ms = 0.
        self.samples = deque(maxlen=3)
        self.last_request = -math.inf
        self.pending = None

    def start(self, anchor, epoch):
        if self.matcher.start(anchor, epoch):
            self.report.update(status="observing", effective=True, trajectory_rate=self.matcher.rate,
                               projection_shift_ms=self.matcher.projection_shift_ms)
        else:
            self.disable("unsupported_anchor")

    def invalidate(self, reason):
        self.samples.clear()
        if self.pending is not None:
            self.report["last_cancelled"] = reason
        self.pending = None
        self.report["last_rejection"] = reason

    def disable(self, reason):
        self.invalidate(reason)
        self.report.update(status=reason, effective=False)

    def _clock_ready(self):
        fb = self.feedback
        if fb.last_receipt is None or not 0 <= fb.clock_uncertainty_s <= .005:
            return False
        error, latency, trusted = fb.last_receipt
        return trusted and abs(latency) <= .020 and abs(error) <= .040

    def _recent_commits(self, when, residual):
        # 双押只算一组。核对的是相对当前输入目标的实际误差，不能把设备卡顿直接当作游戏落后。
        fb = self.feedback
        groups = {}
        errors = []
        if not self._clock_ready():
            return ()
        for index, actual, trusted, received in reversed(fb.receipts):
            if index < fb.minimum_vote_index or when - actual > 1.5:
                break
            if max(actual, received) > when:
                continue
            target = fb.events[index].time
            error = actual - (fb.epoch + target + fb.total_phase_ms / 1000)
            if (not trusted or abs(received - actual) > .020 or abs(error) > .040
                    or (not groups and when - actual > .5)):
                return ()
            groups.setdefault(target, index)
            errors.append(error)
            if len(groups) == 3:
                # 设备正在追赶时不调整。较大的平稳延迟也要先扣除，再要求至少 25 ms 的同向误差。
                if max(errors) - min(errors) > .020:
                    return ()
                if max(map(abs, errors)) > .030 and (max(errors) - min(errors) > .008
                        or abs(residual) - 1000 * math.copysign(1, residual) * median(errors) < 25):
                    return ()
                return tuple(groups.values())
        return ()

    def observe(self, frame, request, completed, vote):
        if not self.report["effective"]:
            return
        row = {"requested_at_s": request, "completed_at_s": completed}
        reason = self._observe(frame, request, completed, vote, row)
        row["reason"] = reason
        if len(self.report["observations"]) < 512:
            self.report["observations"].append(row)
        else:
            self.report["dropped_observations"] += 1

    def _observe(self, frame, request, completed, vote, row):
        fb = self.feedback
        if (not math.isfinite(request) or not math.isfinite(completed)
                or not 0 <= completed - request <= .050 or request - self.last_request < .25):
            self.invalidate("stale_or_slow_frame")
            return "stale_or_slow_frame"
        self.last_request = request
        if not 0 <= fb.clock_uncertainty_s <= .005:
            self.invalidate("untrusted_clock")
            return "untrusted_clock"
        if not fb.receipts or fb.waiting_phase is not None or request < fb.effect_at + .030:
            self.invalidate("waiting_for_execution")
            return "waiting_for_execution"
        match, reason = self.matcher.match(frame, request)
        if match is None:
            self.invalidate(reason)
            return reason
        lag = match.lag_ms
        row.update(lag_ms=lag, heads=len(match.notes), depths=match.depths, lanes=match.lanes, span_px=match.span_px,
                   spread_ms=match.spread_ms, strong=match.strong, note_indices=match.notes)
        # 参考值只取最初接近原点的画面，不跟随卡顿后持续偏移的轨道重新归零。
        if not self.origin_locked and len(self.origin) < 3 and abs(lag) <= 30:
            self.origin.append(lag)
            self.report["baseline_ms"] = median(self.origin)
        use_anchor = not self.origin_locked and len(self.origin) < 2
        if use_anchor and not self.matcher.opening_reference:
            return "awaiting_baseline"
        shift = lag - (self.report["baseline_ms"] or 0.)
        # 首次测到跳变时扣除普通微调已覆盖的同向部分。之后的新判定微调归判定侧，不能反向抵消它。
        ordinary = self.covered_ms if fb.visual_phase_ms else fb.phase_ms
        paid = max(0., min(ordinary, shift)) if shift > 0 else min(0., max(ordinary, shift))
        error = shift - paid - fb.visual_phase_ms
        uncertainty = match.spread_ms / 2 + (completed - request + fb.clock_uncertainty_s) * 1000
        row.update(residual_ms=error, uncertainty_ms=uncertainty, applied_ms=fb.total_phase_ms, covered_ms=paid)
        if abs(error) < 45 or abs(error) - uncertainty < 20:
            self.invalidate("neutral_or_uncertain")
            return "neutral_or_uncertain"
        projected = self.matcher.projection_shift_ms
        if use_anchor and projected is not None:
            if (not match.strong or len(match.notes) < 6 or match.span_px < 180 or abs(error) < 50
                    or abs(error) - uncertainty < 30 or abs(error - projected) > 35):
                self.invalidate("projection_unconfirmed")
                return "projection_unconfirmed"
        elif use_anchor and (not match.strong or abs(error) < 85 or abs(error) - uncertainty < 60):
            self.invalidate("awaiting_baseline")
            return "awaiting_baseline"
        direction = "fast" if error > 0 else "late"
        if (vote == "perfect" or (fb.votes and fb.direction != direction
                and completed - fb.votes[-1]["completed_at_s"] <= 5)
                or (fb.pending and fb.pending["direction"] != direction)):
            self.invalidate("judgement_conflict")
            return "judgement_conflict"
        if self.samples:
            if (request - self.samples[-1]["requested_at_s"] > 2.75
                    or request - self.samples[0]["requested_at_s"] > 5
                    or any(abs(s["residual_ms"] - error) > 20 for s in self.samples)):
                self.invalidate("unstable_or_expired")
            elif len(set(match.notes).difference(self.samples[-1]["note_indices"])) < 2:
                self.invalidate("reused_notes")
                return "reused_notes"
        self.samples.append(row)
        if self.pending is not None:
            return "waiting_for_safe_gap"
        return self._propose(request, completed, use_anchor)

    def _propose(self, request, completed, use_anchor):
        fb = self.feedback
        # 协力保护帧相隔两秒。只在两帧各自含有足够多的独立谱面位置时走快速路径。
        pair = list(self.samples)[-2:]
        severe = len(pair) == 2 and all(s["strong"] and abs(s["residual_ms"]) >= 85
                                        and abs(s["residual_ms"]) - s["uncertainty_ms"] >= 60 for s in pair)
        # 两帧都覆盖足够宽的判定区间时，中幅偏移可以提前申请小步，不能借此取得大步额度。
        # 密集开场需有独立的长轨迹复核，且两帧各有大量不同深度的位置，仍只允许小步。
        dense_opening = (use_anchor and self.matcher.projection_shift_ms is not None and len(pair) == 2
                         and request - self.matcher.epoch <= 5
                         and all(s["heads"] >= 10 and s["depths"] >= 8 and s["lanes"] >= 5
                                 and s["span_px"] >= 240 and s["spread_ms"] <= 12 for s in pair))
        rapid = severe or dense_opening or (not use_anchor and len(pair) == 2 and all(
            s["strong"] and s["heads"] >= 5 and s["depths"] >= 4 and s["span_px"] >= 180
            and abs(s["residual_ms"]) >= 50 and abs(s["residual_ms"]) - s["uncertainty_ms"] >= 30
            for s in pair))
        if (use_anchor or not rapid) and not dense_opening and len(self.samples) < 3:
            return "collecting"
        if not rapid and fb.pending is not None:
            self.invalidate("tap_feedback_priority")
            return "tap_feedback_priority"
        rows = pair if rapid and (not use_anchor or dense_opening) else list(self.samples)
        measured = median(s["residual_ms"] for s in rows)
        commits = self._recent_commits(request, measured)
        if not commits:
            return "device_not_settled"
        limit = 120 if severe and not dense_opening else 45
        step = math.copysign(min(limit, round(abs(measured) / 5) * 5), measured)
        phase = max(-180., min(180., fb.visual_phase_ms + step))
        phase = max(-200. - fb.phase_ms, min(200. - fb.phase_ms, phase))
        if phase == fb.visual_phase_ms:
            return "correction_limit"
        self.origin_locked = True
        self.report.update(reference="opening" if use_anchor else self.report.get("reference", "playback"),
                           baseline_ms=self.report["baseline_ms"] or 0.)
        self.pending = {"at": completed, "phase_ms": phase, "rapid": rapid, "evidence": rows,
                        "residual_ms": measured, "dense_opening": dense_opening,
                        "covered_ms": rows[-1]["covered_ms"],
                        "commit_indices": commits, "expires": min(rows[0]["requested_at_s"] + 5, completed + 1.5)}
        fb.invalidate("visual_clock_priority")
        return "rapid_proposed" if rapid else "proposed"

    def proposal(self, now, next_index):
        if self.pending is None:
            return None
        fb = self.feedback
        if not self.pending["at"] <= now <= self.pending["expires"]:
            self.invalidate("proposal_expired")
        elif not self._clock_ready():
            self.invalidate("device_clock_changed")
        elif fb.waiting_phase is not None or fb.pending is not None:
            self.invalidate("phase_changed")
        elif next_index >= len(fb.events) or (fb.epoch + fb.events[next_index].time
                + (self.pending["phase_ms"] + fb.phase_ms) / 1000 > self.pending["expires"] + .45):
            self.invalidate("no_timely_action")
        elif not self._recent_commits(now, self.pending["residual_ms"]):
            return None
        else:
            return self.pending["phase_ms"]
        return None

    def applied(self, now):
        fb = self.feedback
        phase = self.pending["phase_ms"]
        application = {**self.pending, "source": "visual_clock", "old_ms": fb.visual_phase_ms,
                       "new_ms": phase, "applied_at_s": now, "status": "waiting-for-publication",
                       "first_action_index": None}
        self.report["applications"].append(application)
        self.report["correction_ms"] = phase
        self.covered_ms = self.pending["covered_ms"] if phase else 0.
        fb.applied(phase, now, visual_application=application)
        self.pending = None
        self.samples.clear()
