from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from project_sekai import diagnostics, native_engine
from project_sekai.chart_player import Touch, compile_touches
from project_sekai.native_player import NativePlayer
from project_sekai.solo_live import SoloLive
from project_sekai.sus_chart import Chart, Gesture, Point
from project_sekai.tap_feedback import TapFeedback
from project_sekai.visual_clock import ClockMatch, ClockMatcher, VisualClock
from test_native_playback import Clock, ScriptDevice


def chart_for_clock(count=120):
    return Chart(tuple(Gesture((Point(i / 8, 2 + 2 * (i % 5), 2),), "tap")
                       for i in range(count)), 480, ((0, 120),))


def dense_gold_chart(count=100):
    notes = []
    for i in range(count):
        width = 2 + (i // 3) % 3
        point = Point(i * .06, 2 + (i * 5 + i // 7) % 9, width, kind=2)
        notes.append(Gesture((point,), "tap", critical=True))
    return Chart(tuple(notes), 480, ((0, 120),))


def contaminated_anchor():
    opening = anchor()
    opening["trajectory_rate"] = 1.405
    opening["fit"]["residual_pixels"] = 9.
    opening["samples"] = [(t, 600 * math.exp(1.34 * (t - 1000.045)) - 30 - (11 if i < 2 else 0))
                          for i, (t, _) in enumerate(opening["samples"])]
    return opening


def anchor(epoch=1000., rate=1.34):
    return {"epoch": epoch, "first_note_time": 0., "trajectory_rate": rate, "capture_clock": "request_start",
            "samples": [(epoch - t, 600 * math.exp(-rate * t) - 30) for t in np.linspace(1.5, .65, 20)],
            "fit": {"model": "perspective", "first_hit": epoch, "sample_count": 20,
                    "window_seconds": .85, "residual_pixels": 2.}}


def render_heads(chart, elapsed, lag_ms, rate=1.34):
    # 只画几何亮芯，不依赖玩家截图、已下载谱面或设备。
    result = np.zeros((720, 1280, 3), dtype=np.uint8)
    for gesture in chart.gestures:
        point = gesture.points[0]
        scale = math.exp(-rate * (point.time + lag_ms / 1000 - elapsed))
        y = 600 * scale - 30
        if not 100 < y < 525:
            continue
        x = 640 + (point.x - 640) * scale
        half = (point.width * 1000 / 12 - 12) * scale / 2
        color = (255, 238, 226) if gesture.kind == "tap" else (238, 253, 218)
        if gesture.critical:
            color = (210, 255, 255)
        result[round(y - 20 * scale):round(y + 20 * scale), round(x - half):round(x + half)] = color
    return result


class MatchTests(unittest.TestCase):
    def test_dense_gold_refits_projection_only_and_rejects_flick_or_contaminated_tail(self):
        chart = dense_gold_chart()
        data = contaminated_anchor()
        matcher = ClockMatcher(chart)
        self.assertTrue(matcher.start(data, 1000.))
        self.assertAlmostEqual(matcher.rate, 1.34)
        self.assertAlmostEqual(matcher.projection_shift_ms, 45)
        self.assertEqual(matcher.epoch, data["epoch"])
        self.assertEqual(data["trajectory_rate"], 1.405)
        frame = render_heads(chart, 1., 70)
        match, reason = matcher.match(frame, 1001.)
        self.assertEqual(reason, "matched")
        self.assertTrue(match.strong)
        self.assertGreaterEqual(len(match.notes), 10)
        self.assertAlmostEqual(match.lag_ms, 70, delta=2)
        flicks = replace(chart, gestures=tuple(replace(g, flick=1) for g in chart.gestures))
        self.assertFalse(ClockMatcher(flicks).start(data, 1000.))
        data["samples"][-3] = (data["samples"][-3][0], 220.)
        self.assertFalse(ClockMatcher(chart).start(data, 1000.))

    def test_projection_accounts_for_lane_width_and_time_in_both_directions(self):
        chart = chart_for_clock()
        for lag in (-125, 0, 135):
            m = ClockMatcher(chart)
            self.assertTrue(m.start(anchor(), 1000.))
            frame = render_heads(chart, 2.08, lag)
            match, reason = m.match(frame, 1002.08)
            self.assertEqual(reason, "matched")
            self.assertTrue(match.strong)
            self.assertAlmostEqual(match.lag_ms, lag, delta=2)
            self.assertEqual(m.match(frame, 1002.85)[1], "duplicate_heads")

    def test_no_weak_projection_or_unsupported_source(self):
        chart = chart_for_clock()
        for field, value in (("model", "linear"), ("window_seconds", .05),
                             ("sample_count", 6), ("residual_pixels", 20)):
            data = anchor()
            data["fit"][field] = value
            self.assertFalse(ClockMatcher(chart).start(data, 1000.))
        self.assertFalse(ClockMatcher(chart).start(anchor(500.), 1000.))
        for changes in ({"critical": True}, {"kind": "trace"}, {"flick": 1}):
            hidden = replace(chart, gestures=tuple(replace(g, **changes) for g in chart.gestures))
            self.assertFalse(ClockMatcher(hidden).start(anchor(), 1000.))
        matcher = ClockMatcher(chart)
        matcher.start(anchor(), 1000.)
        self.assertEqual(matcher.match(np.zeros((360, 640, 3), np.uint8), 1001.)[1], "unsupported_frame")
        self.assertEqual(matcher.match(np.zeros((720, 1280, 3), np.uint8), 1001.)[1], "insufficient_heads")
        wide = replace(chart, gestures=tuple(Gesture((replace(g.points[0], width=3),), "tap")
                                            for g in chart.gestures))
        self.assertIsNone(matcher.match(render_heads(wide, 2., 130), 1002.)[0])

    def test_repetitions_chords_and_green_tail_aliases_are_not_independent(self):
        events = [(120 + i, i, i, 200 + 100 * i, i / 8, 150 + i * 40, "tap") for i in range(5)]
        rival = [(lag - 180, h, j + 20, lane, t + .18, y, kind) for lag, h, j, lane, t, y, kind in events]
        self.assertEqual(ClockMatcher._unique_cluster(events + rival)[1], "ambiguous_pattern")
        for column, value in ((1, 0), (2, 0), (3, 200), (4, .25), (5, 180), (6, "slide")):
            rows = [(*row[:column], value, *row[column + 1:]) for row in events]
            self.assertIsNone(ClockMatcher._unique_cluster(rows)[0])


class ClockEvidenceTests(unittest.TestCase):
    def setUp(self):
        chart = chart_for_clock()
        self.fb = TapFeedback(chart, compile_touches(chart), 45)
        self.fb.start(1000., -51)
        self.visual = VisualClock(chart, self.fb)
        self.visual.start(anchor(), 1000.)
        self.next_index = 0
        self.sequence = 0

    def feed(self, at, lag, *, trusted=True, drift=0., strong=True, reuse=False,
             vote="unknown_no_vote", capture=.010, uncertainty=.002, broad=False, delivery=.001):
        while self.next_index < len(self.fb.events):
            i = self.next_index
            target = self.fb.epoch + self.fb.events[i].time + self.fb.total_phase_ms / 1000
            if target + drift > at:
                break
            self.fb.receipt({"index": i, "time": target}, target + drift, target + drift + delivery,
                            trusted, uncertainty)
            self.next_index += 1
        if not reuse:
            self.sequence += 10
        ids = tuple(range(self.sequence, self.sequence + (5 if strong else 3)))
        match = ClockMatch(lag, 6, ids, 3, 5 if broad else 3, 210 if broad else 152)
        self.visual.matcher.match = Mock(return_value=(match, "matched") if lag is not None else (None, "unknown"))
        self.visual.observe(None, at, at + capture, vote)
        return self.visual.report["observations"][-1]["reason"]

    def baseline(self):
        self.feed(1001., 10)
        self.feed(1003., 10)

    def test_two_strong_frames_and_three_recent_on_time_commits(self):
        for sign in (-1, 1):
            self.setUp()
            self.baseline()
            self.assertEqual(self.feed(1005., 10 + sign * 135, drift=.12), "collecting")
            self.assertEqual(self.feed(1007., 10 + sign * 130), "rapid_proposed")
            self.assertEqual(self.visual.proposal(1007.02, self.next_index), sign * 120)
            self.assertEqual(len(set(self.visual.pending["commit_indices"])), 3)
            self.assertEqual(self.fb.phase_ms, 0)
            self.assertIsNone(self.fb.pending)

    def test_first_frames_already_offset_require_reliable_opening_and_a_third_strong_match(self):
        for trusted in (True, False):
            self.setUp()
            data = anchor()
            if not trusted:
                data["samples"] = [(t - .1, y) for t, y in data["samples"]]
            self.visual.start(data, 1000.)
            self.feed(1001., 128)
            self.feed(1003., 130)
            self.assertIsNone(self.visual.pending)
            self.feed(1005., 135)
            self.assertEqual(bool(self.visual.pending), trusted)
            if trusted:
                self.assertEqual(self.visual.report["reference"], "opening")
                self.assertEqual(len(self.visual.pending["evidence"]), 3)

    def test_independent_projection_and_dense_gold_report_before_and_after_opening(self):
        early = (.35, 1.1)
        for lag, times in ((70, early), (-70, early), (135, early), (70, (5.15, 5.9, 6.65))):
            chart = dense_gold_chart(150)
            fb = TapFeedback(chart, compile_touches(chart), 45)
            epoch = np.float64(1000.)
            fb.start(epoch, -51)
            visual = VisualClock(chart, fb)
            visual.start(contaminated_anchor(), epoch)
            cursor = 0
            for elapsed in times:
                while cursor < len(fb.events):
                    target = fb.epoch + fb.events[cursor].time
                    if target > 1000 + elapsed - .005:
                        break
                    fb.receipt({"index": cursor, "time": target}, target, target + .001, True, .001)
                    cursor += 1
                visual.observe(render_heads(chart, elapsed, lag), 1000 + elapsed, 1000.01 + elapsed, "unknown_no_vote")
            if lag == 70:
                self.assertIsNotNone(visual.pending, visual.report)
                now = 1000.02 + times[-1]
                self.assertEqual(visual.proposal(now, cursor), 45)
                visual.applied(now)
                # 超过开场窗口时，短路比较的假值也必须能作为 JSON 布尔值写进纠偏记录。
                application = json.loads(json.dumps(visual.report))["applications"][0]
                self.assertIs(application["dense_opening"], times == early)
                self.assertIs(application["rapid"], times == early)
            else:
                self.assertIsNone(visual.pending)

    def test_rapid_moderate_shift_requires_broad_coverage_and_caps_at_45(self):
        self.baseline()
        self.feed(1005., 70, broad=True)
        self.feed(1007., 70, broad=True)
        self.assertIsNotNone(self.visual.pending)
        self.assertEqual(self.visual.pending["phase_ms"], 45)

    def test_small_sustained_shift_needs_three_frames_and_is_capped(self):
        self.baseline()
        self.feed(1005., 70)
        self.feed(1007., 70)
        self.assertIsNone(self.visual.pending)
        self.assertEqual(self.feed(1009., 72), "proposed")
        self.assertEqual(self.visual.pending["phase_ms"], 45)
        self.assertFalse(self.visual.pending["rapid"])

    def test_direction_conflicts_stale_frames_unknowns_and_reused_notes_reset_window(self):
        for case in ("perfect", "untrusted", "late", "duplicate", "slow", "reverse", "missing", "weak", "gap"):
            with self.subTest(case=case):
                self.setUp()
                self.baseline()
                self.feed(1005., 130)
                if case == "late":
                    self.fb.votes = [{"completed_at_s": 1006.}]
                    self.fb.direction = "late"
                self.feed(1009. if case == "gap" else 1007.,
                          None if case == "missing" else -120 if case == "reverse" else 131,
                          reuse=case == "duplicate", vote="perfect" if case == "perfect" else "unknown_no_vote",
                          capture=.09 if case == "slow" else .01, strong=case != "weak",
                          uncertainty=.040 if case == "untrusted" else .001)
                self.assertIsNone(self.visual.pending)

    def test_wait_recovery_and_sparse_or_stale_receipts_block_application(self):
        for changes in ({"trusted": False}, {"drift": .043}, {"delivery": .045}):
            self.setUp()
            self.baseline()
            self.feed(1005., 130)
            self.assertEqual(self.feed(1007., 130, **changes), "device_not_settled")
            self.assertIsNone(self.visual.pending)
        self.fb.receipts.clear()
        self.assertFalse(self.visual._recent_commits(1007., 120))
        self.setUp()
        self.feed(1001., 10)
        self.fb.receipts.clear()
        self.fb.receipts.extend([(0, self.fb.epoch, True, self.fb.epoch + .001)] * 4)
        self.assertFalse(self.visual._recent_commits(1000.1, 120))

    def test_late_or_erratic_execution_rechecked_after_proposal_and_before_publication(self):
        self.baseline()
        self.feed(1005., 130)
        self.feed(1007., 130)
        self.assertIsNotNone(self.visual.pending)
        # 最后一次抬手发生卡顿时，不能借用之前的三组正常 DOWN 回执。
        self.fb.last_receipt = (.101, .001, True)
        self.assertIsNone(self.visual.proposal(1007.02, self.next_index))
        self.assertIsNone(self.visual.pending)
        self.fb.last_receipt = (.035, .001, True)
        self.fb.receipts.clear()
        for i in (0, 2, 4):
            t = self.fb.epoch + self.fb.events[i].time + .035
            self.fb.receipts.append((i, t, True, t + .001))
        self.assertFalse(self.visual._recent_commits(1000.3, 50))
        self.assertTrue(self.visual._recent_commits(1000.3, 70))
        i, t, trusted, received = self.fb.receipts.pop()
        self.fb.receipts.append((i, t - .013, trusted, received - .013))
        self.assertFalse(self.visual._recent_commits(1000.3, 70))

    def test_expiration_missing_hud_and_no_timely_next_action(self):
        for reason in ("late", "missing_hud", "end", "long_break"):
            self.setUp()
            self.baseline()
            self.feed(1005., 140)
            self.feed(1007., 140)
            self.assertIsNotNone(self.visual.pending)
            if reason == "missing_hud":
                self.visual.invalidate("missing_hud")
            index = {"long_break": len(self.fb.events) - 1, "end": len(self.fb.events)}.get(reason, self.next_index)
            self.assertIsNone(self.visual.proposal(1009. if reason == "late" else 1007.02, index))
            self.assertIsNone(self.visual.pending)

    def test_execution_fence_subtracts_both_sources_once_and_does_not_spend_tap_first_step(self):
        self.baseline()
        self.fb.phase_ms = 30
        self.feed(1005., 144)
        self.feed(1007., 145)
        self.assertEqual(self.visual.pending["phase_ms"], 105)
        self.visual.applied(1007.02)
        self.assertEqual(self.fb.total_phase_ms, 135)
        self.assertEqual(self.feed(1007.5, 145), "waiting_for_execution")
        self.assertEqual(self.fb.observe({}, 1007.5, 1007.52), "waiting_for_execution")
        i = self.next_index
        self.fb.published({"events": [{"index": i, "time": 1007.7, "game_phase_correction_ms": 135}]})
        self.assertEqual(self.visual.report["applications"][0]["status"], "waiting-for-execution")
        self.feed(1009., 145)
        self.assertEqual(self.visual.report["applications"][0]["status"], "executed")
        self.assertFalse(self.fb.first_effective)
        self.feed(1010., 147)
        self.assertIsNone(self.visual.pending)
        self.feed(1011., 10)
        self.feed(1012., 10)
        self.assertEqual(self.visual.pending["phase_ms"], 0.)
        self.assertEqual(self.fb.phase_ms, 30)

    def test_later_judgement_corrections_are_not_undone_by_a_stable_game_clock(self):
        self.baseline()
        self.feed(1005., 130)
        self.feed(1007., 130)
        self.visual.applied(1007.02)
        self.fb.published({"events": [{"index": self.next_index, "time": 1007.2,
                                       "game_phase_correction_ms": 120}]})
        self.feed(1008., 130)
        self.fb.phase_ms = 60
        for at in (1009., 1010., 1011.):
            self.assertEqual(self.feed(at, 130), "neutral_or_uncertain")
        self.assertIsNone(self.visual.pending)
        self.assertEqual(self.fb.total_phase_ms, 180.)


@unittest.skipUnless(native_engine.available(), "需先构建 Native")
class VisualNativeTests(unittest.TestCase):
    def timeline(self, events):
        timeline = native_engine.module().Timeline([asdict(t) for t in events])
        timeline.start(10., 10., 0)
        return timeline

    def test_both_owners_share_one_effect_and_keep_their_limits(self):
        events = [Touch(t, 2, 0, "down", 500) if i % 2 == 0 else Touch(t, 0, 0, "up")
                  for i, t in enumerate((.1, .13, .9, .93, 1.8, 1.83, 2.8, 2.83, 4., 4.1))]
        line = self.timeline(events)
        self.assertFalse(line.try_set_visual_clock_phase(120, 10., 0))
        first = line.next(10.)
        for bad in (121., -121., float("nan")):
            with self.assertRaises(ValueError):
                line.try_set_visual_clock_phase(bad, 10.2, 2)
        with self.assertRaises(ValueError):
            line.try_set_tap_feedback_phase(46, 10.2, 2)
        self.assertFalse(line.try_set_visual_clock_phase(120, 10.2, 1))
        self.assertFalse(line.try_set_visual_clock_phase(120, 10.49, 2))
        self.assertTrue(line.try_set_visual_clock_phase(120, 10.2, 2))
        self.assertFalse(line.try_set_tap_feedback_phase(45, 10.21, 2))
        self.assertFalse(line.try_set_visual_clock_phase(180, 10.21, 2))
        self.assertAlmostEqual(first["events"][0]["time"], 10.1)
        self.assertFalse(line.next(10.31)["events"])
        second = line.next(10.81)
        self.assertAlmostEqual(second["events"][0]["time"], 11.02)
        self.assertTrue(line.try_set_tap_feedback_phase(45, 11.2, 4))
        third = line.next(11.31)
        self.assertAlmostEqual(third["events"][0]["time"], 11.965)
        self.assertFalse(line.try_set_visual_clock_phase(180, 11.97, 6))
        self.assertTrue(line.try_set_visual_clock_phase(150, 11.968, 6))

    def test_no_retiming_during_hold_or_across_simultaneous_contacts(self):
        events = (Touch(.1, 2, 0, "down", 500), Touch(.3, 2, 1, "down", 300), Touch(.35, 0, 1, "up"),
                  Touch(.6, 1, 0, "move", 600), Touch(.8, 0, 0, "up"),
                  Touch(1.3, 2, 0, "down", 500), Touch(1.3, 2, 1, "down", 300),
                  Touch(1.4, 0, 0, "up"), Touch(1.4, 0, 1, "up"))
        line = self.timeline(events)
        self.assertEqual(line.next_for_feedback(10., -110.)["end"], 10.5)
        self.assertFalse(line.try_set_visual_clock_phase(-110, 10.4, 3))
        window = line.next_for_feedback(10.4, -110.)
        self.assertEqual([e["index"] for e in window["events"]], [3, 4])
        self.assertTrue(line.try_set_visual_clock_phase(-110, 10.81, 5))
        chord = line.next(window["end"] - .19)["events"]
        self.assertEqual(chord[0]["time"], chord[1]["time"])
        self.assertAlmostEqual(chord[0]["time"], 11.19)

    def test_missing_ack_returns_to_normal_publication_before_starvation(self):
        events = (Touch(.3, 2, 0, "down", 500), Touch(.325, 0, 0, "up"),
                  Touch(.425, 2, 0, "down", 500), Touch(.450, 0, 0, "up"))
        line = self.timeline(events)
        first = line.next_for_feedback(10., 120.)
        self.assertEqual(len(first["events"]), 2)
        self.assertFalse(line.try_set_visual_clock_phase(120, 10.3, 0))
        self.assertIsNone(line.next_for_feedback(10.3, 120.))
        last = line.next_for_feedback(first["end"] - .079, 120.)
        self.assertTrue(last["final"])
        self.assertAlmostEqual(last["events"][0]["time"], 10.425)
        self.assertEqual(line.underflows, 0)

    def test_end_of_window_just_after_up_extends_only_unpublished_idle_time(self):
        for released in (.41, .46):
            line = self.timeline((Touch(.18, 2, 0, "down", 500), Touch(released, 0, 0, "up"),
                                  Touch(released + .2, 2, 0, "down", 350), Touch(.8, 0, 0, "up")))
            self.assertEqual(len(line.next(10.)["events"]), 2)
            extra = line.next_for_feedback(10.31, 45.)
            self.assertFalse(extra["events"])
            self.assertEqual(line.sent, 2)
            self.assertLess(extra["end"], 10 + released + .2)
            self.assertTrue(line.try_set_visual_clock_phase(45., 10 + released + .035, 2))
            second = line.next(extra["end"] - .07)
            self.assertAlmostEqual(second["events"][0]["time"], 10 + released + .245)
            self.assertEqual(line.underflows, 0)

    def test_rapid_scheduling_reaches_the_first_available_gap_after_three_actual_greats(self):
        # 固定半秒分块会反复落在下一键前 60 ms，只有切到上一键抬起后的空隙才能及时生效。
        times = [.1, .8, 1.5] + [1.81 + i * .25 for i in range(24)]
        chart = Chart(tuple(Gesture((Point(t, 4, 2),), "tap") for t in times), 480, ((0, 120),))
        for enabled, votes in ((False, 3), (True, 2), (True, 3)):
            clock = Clock()
            device = ScriptDevice(clock)
            sent = []

            def observe(seconds):
                clock.sleep(seconds)
                n = len(sent)
                if n < votes and clock() >= 1000 + times[n] + .08:
                    sent.append(n)
                    player.observe_tap_feedback({"reason": "confirmed", "direction": "fast",
                                                 "judgement": "great", "combo_signature": str(n)},
                                                clock() - .01, clock())

            with tempfile.TemporaryDirectory() as temp, patch.object(native_engine, "VISUAL_CLOCK", enabled):
                player = NativePlayer(None, compile_touches(chart), Path(temp), lambda: False,
                                      clock=clock, sleeper=observe, device=device, tap_feedback_initial_step_ms=45,
                                      tap_feedback_chart=chart)
                player.prepare()
                try:
                    result = player.play(1000., 0)
                finally:
                    player.close()
            applied = result["tap_feedback"]["applications"]
            self.assertEqual(bool(applied), enabled and votes == 3, result["tap_feedback"])
            if applied:
                self.assertEqual(applied[0]["status"], "executed")
                self.assertEqual([v["action_index"] for v in applied[0]["evidence"]], [0, 2, 4])
                self.assertLess(applied[0]["executed_at_s"], 1002.7)
                self.assertEqual(result["game_phase_correction_ms"], 45)
            self.assertEqual(result["queue_underflows"], 0)

    def run_clock(self, *, enabled=True, feedback=True, invalid=False, lose_hud=False, anchor_ok=True,
                  epoch=1000.2, lag_ms=135):
        chart = chart_for_clock(96)
        events = compile_touches(chart)
        clock = Clock()
        device = ScriptDevice(clock)
        host = object.__new__(SoloLive)
        host.life_guard = SimpleNamespace(zero_streak=0, zero_confirmed=False)
        host.game_timing_templates = Mock()
        host.game_timing_templates.observe.return_value = {"reason": "great_unconfirmed"}
        requests = []

        def observe():
            start = clock()
            lag = 0 if len(requests) < 2 else lag_ms
            requests.append(start)
            frame = render_heads(chart, start - epoch, lag)
            clock.sleep(.010)
            host.observe_tap_feedback(frame, start, clock(), not lose_hud or len(requests) != 4)

        with tempfile.TemporaryDirectory() as temp, patch.object(native_engine, "VISUAL_CLOCK", enabled):
            player = NativePlayer(None, events, Path(temp), lambda: False, clock=clock,
                                  sleeper=clock.sleep, device=device, idle_observer=observe,
                                  tap_feedback_initial_step_ms=45 if feedback else None,
                                  tap_feedback_chart=chart if feedback else None)
            if invalid:
                player.visual_clock.matcher.match = Mock(side_effect=ValueError("识别故障"))
            player.prepare()
            try:
                result = host.play_native(player, epoch, -51,
                                          report={"start_anchor": anchor(epoch) if anchor_ok else {}})
            finally:
                player.close()
            self.assertIsNone(host.tap_feedback_player)
            self.assertTrue(result["release_confirmed"])
            self.assertEqual(result["queue_underflows"], 0)
            self.assertEqual(result["executed_actions"], len(events))
            self.assertEqual(result["frozen_timing_offset_ms"], -51)
            return result, player.action_receipts, device.commands, requests

    def test_fitted_epoch_report_round_trip_with_and_without_visual_correction(self):
        # 实机首音由拟合得到，普通 Python 浮点夹具无法复现观察记录中的 NumPy 布尔值。
        for lag in (0, 135):
            with self.subTest(lag=lag), tempfile.TemporaryDirectory() as temp:
                result, *_ = self.run_clock(epoch=np.float64(1000.2), lag_ms=lag)
                path = Path(temp) / "report.json"
                diagnostics.write_json(path, {"playback": result})
                saved = json.loads(path.read_text(encoding="utf-8"))["playback"]
                visual = saved["visual_clock"]
                self.assertTrue(any(row.get("strong") is True for row in visual["observations"]))
                self.assertEqual(saved["game_phase_correction_ms"], 120 if lag else 0)
                self.assertEqual(len(visual["applications"]), 1 if lag else 0)
                if lag:
                    application = visual["applications"][0]
                    self.assertEqual(application["status"], "executed")
                    self.assertIs(application["rapid"], True)
                    self.assertIs(application["dense_opening"], False)
                    self.assertIs(application["evidence"][0]["strong"], True)

    def test_real_projection_and_idle_callback_reach_first_execution_once(self):
        result, receipts, commands, requests = self.run_clock()
        control, ref, _, _ = self.run_clock(enabled=False)
        self.assertNotIn("visual_clock", control)
        self.assertFalse(result["tap_feedback"]["applications"])
        self.assertGreaterEqual(len(requests), 5)
        self.assertGreaterEqual(min(b - a for a, b in zip(requests, requests[1:])), .75)
        apps = result["visual_clock"]["applications"]
        self.assertEqual(len(apps), 1, result["visual_clock"])
        app = apps[0]
        self.assertTrue(app["rapid"])
        self.assertEqual(app["status"], "executed")
        self.assertEqual(app["new_ms"], 120)
        self.assertLess(app["executed_at_s"] - app["at"], 1.5)
        self.assertEqual(result["game_phase_applications"][0]["reason"], "visual-clock")
        self.assertEqual(result["game_phase_applications"][0]["status"], "executed")
        first = app["first_action_index"]
        self.assertEqual([r["index"] for r in receipts], list(range(len(ref))))
        for i, (receipt, original) in enumerate(zip(receipts, ref)):
            self.assertAlmostEqual(receipt["effective_target_relative_s"] - original["effective_target_relative_s"],
                                   .120 if i >= first else 0)
        self.assertEqual(len([c for c in commands if c.startswith("d ")]), 96)
        missing, _, _, _ = self.run_clock(lose_hud=True)
        self.assertGreater(missing["visual_clock"]["applications"][0]["at"], app["at"] + .75)

    def test_disabled_missing_anchor_missing_api_and_detector_fault_leave_playback_intact(self):
        _, _, baseline, _ = self.run_clock(enabled=False)
        for opts in ({"invalid": True}, {"feedback": False}, {"anchor_ok": False}):
            result, _, commands, _ = self.run_clock(**opts)
            self.assertFalse(result.get("visual_clock", {}).get("effective"))
            self.assertEqual(commands, baseline)
        native = native_engine.module()
        timeline = native.Timeline

        class OldTimeline:
            def __init__(self, events):
                self.inner = timeline(events)

            def __getattr__(self, name):
                if name == "try_set_visual_clock_phase":
                    raise AttributeError(name)
                return getattr(self.inner, name)

        with patch.object(native, "Timeline", OldTimeline):
            result, _, commands, _ = self.run_clock()
        self.assertEqual(commands, baseline)
        self.assertEqual(result["visual_clock"]["status"], "unavailable")
        self.assertTrue(result["tap_feedback"]["effective"])
