import json
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from project_sekai import native_engine
from project_sekai.chart_player import Touch, compile_touches
from project_sekai.native_player import NativePlayer
from project_sekai.sus_chart import Chart, Gesture, Point
from project_sekai.tap_feedback import TapFeedback
from test_native_playback import Clock, ScriptDevice


def chart_at(*times):
    return Chart(tuple(Gesture((Point(value, 5, 1),), "tap") for value in times), 480, ((0, 120),))


class TapFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.chart = chart_at(.1, 2.1, 4.1, 6.1, 8.1, 10.1, 12.1)
        self.events = compile_touches(self.chart)
        self.guard = TapFeedback(self.chart, self.events, 45)
        self.guard.start(1000, 0)

    def vote(self, number, direction="fast", **changes):
        index = number * 2
        actual = 1000 + self.events[index].time
        self.guard.receipt({"index": index, "time": actual}, actual, actual + .002, True)
        evidence = {"reason": "confirmed", "direction": direction, "judgement": "great", "combo_signature": str(number)}
        evidence.update(changes)
        return self.guard.observe(evidence, actual + .08, actual + .10)

    def test_three_unique_commits_each_direction_and_ten_second_window(self):
        for direction, phase in (("fast", 45), ("late", -45)):
            self.setUp()
            self.assertEqual(self.vote(0, direction), "vote")
            self.assertEqual(self.vote(1, direction), "vote")
            self.assertEqual(self.vote(2, direction), "proposed")
            self.assertEqual(self.guard.pending["phase_ms"], phase)
        self.setUp()
        self.vote(0)
        self.vote(1)
        self.assertEqual(self.vote(6), "vote")
        self.assertIsNone(self.guard.pending)

    def test_actual_effect_ack_required_before_subsequent_step_and_total_limit(self):
        for number in range(3):
            self.vote(number)
        self.guard.applied(45, 1004.3)
        self.assertFalse(self.guard.first_effective)
        self.assertEqual(self.vote(3), "waiting_for_execution")
        self.guard.published({"events": [{"index": 6, "time": 1006.145, "game_phase_correction_ms": 45}]})
        self.assertFalse(self.guard.first_effective)
        self.guard.receipt({"index": 6, "time": 1006.145}, 1006.145, 1006.147, True)
        self.assertTrue(self.guard.first_effective)
        # 生效后以已移动的时间轴重新建立三个独立证据，不能复用前一组。
        for number in (4, 5, 6):
            index = number * 2
            actual = 1000 + self.events[index].time + .045
            self.guard.receipt({"index": index, "time": actual}, actual, actual + .002, True)
            self.guard.observe({"reason": "confirmed", "direction": "fast", "judgement": "great", "combo_signature": f"new{number}"}, actual + .08, actual + .10)
        self.assertEqual(self.guard.pending["phase_ms"], 60)

    def test_subsequent_reverse_step_is_thirty_after_effective_ack(self):
        for number in range(3): self.vote(number)
        self.guard.applied(45, 1004.3)
        self.guard.published({"events": [{"index": 6, "time": 1006.145, "game_phase_correction_ms": 45}]})
        self.guard.receipt({"index": 6, "time": 1006.145}, 1006.145, 1006.147, True)
        for number in (4, 5, 6):
            index = number * 2
            actual = 1000 + self.events[index].time + .045
            self.guard.receipt({"index": index, "time": actual}, actual, actual + .002, True)
            self.guard.observe({"reason": "confirmed", "direction": "late", "judgement": "great", "combo_signature": f"reverse{number}"}, actual + .08, actual + .10)
        self.assertEqual(self.guard.pending["phase_ms"], 15)

    def test_perfect_reverse_duplicate_unknown_and_invalidation_clear_votes(self):
        self.vote(0)
        self.assertEqual(self.vote(1, judgement="perfect", reason="perfect_confirmed"), "perfect")
        self.assertFalse(self.guard.votes)
        self.vote(2)
        self.vote(3, "late")
        self.assertEqual(len(self.guard.votes), 1)
        self.assertEqual(self.vote(4, "late", combo_signature="3"), "duplicate_combo")
        self.assertFalse(self.guard.votes)
        self.vote(5)
        self.guard.invalidate()
        self.assertFalse(self.guard.votes)

    def test_reject_slow_out_of_order_untrusted_and_duplicate_tap(self):
        self.vote(0)
        evidence = {"reason": "confirmed", "direction": "fast", "judgement": "great", "combo_signature": "other"}
        self.assertEqual(self.guard.observe(evidence, 1000.19, 1000.4), "stale_or_slow_frame")
        self.assertEqual(self.guard.observe(evidence, 999, 999.1), "stale_or_slow_frame")
        self.assertEqual(self.guard.observe(evidence, 1000.21, 1000.22), "duplicate_tap")
        self.guard.receipt({"index": 2, "time": 1002.1}, 1002.1, 1002.3, True)
        evidence["combo_signature"] = "untrusted"
        self.assertEqual(self.guard.observe(evidence, 1002.18, 1002.2), "ambiguous_or_untrusted_commit")

    def test_mapping_excludes_chord_flick_trace_hold_and_touch_conflict(self):
        gestures = (
            Gesture((Point(.1, 3, 1),), "tap"), Gesture((Point(.1, 7, 1),), "tap"),
            Gesture((Point(2, 3, 1), Point(4, 3, 1)), "slide"), Gesture((Point(3, 7, 1),), "tap"),
            Gesture((Point(5, 3, 1),), "tap", 1), Gesture((Point(6, 3, 1),), "trace"),
            Gesture((Point(8, 3, 1),), "tap"))
        chart = Chart(gestures, 480, ((0, 120),))
        events = compile_touches(chart)
        guard = TapFeedback(chart, events, 45)
        self.assertEqual(list(guard.eligible.values()), [8])
        conflicting = (Touch(8, 2, 0, "down", 2), Touch(8.024, 0, 0, "up", 2))
        self.assertFalse(TapFeedback(chart_at(8), conflicting, 45).eligible)

    def test_successor_and_ambiguous_actual_commits_cannot_vote(self):
        chart = chart_at(.1, .22)
        events = compile_touches(chart)
        guard = TapFeedback(chart, events, 45)
        guard.start(1000, 0)
        guard.receipt({"index": 0, "time": 1000.1}, 1000.1, 1000.102, True)
        evidence = {"reason": "confirmed", "direction": "fast", "judgement": "great", "combo_signature": "a"}
        self.assertEqual(guard.observe(evidence, 1000.18, 1000.20), "competing_judgement")
        guard.receipt({"index": 2, "time": 1000.22}, 1000.22, 1000.222, True)
        evidence["combo_signature"] = "b"
        self.assertEqual(guard.observe(evidence, 1000.26, 1000.28), "ambiguous_or_untrusted_commit")

    def test_initial_integer_range(self):
        for invalid in (29, 46, 30.0, True, None):
            with self.assertRaises(ValueError):
                TapFeedback(self.chart, self.events, invalid)
        for initial in (30, 36, 45):
            self.assertEqual(TapFeedback(self.chart, self.events, initial).initial_step_ms, initial)

    def test_recent_actual_competitor_in_capture_interval_rejects_even_if_target_far(self):
        for kind in ("down", "move", "up"):
            self.setUp()
            self.guard.receipt({"index": 0, "time": 1000.1}, 1000.1, 1000.102, True)
            # 后继实际提前进入截图期间，其谱面目标仍在两秒后，不能依赖目标窗口排除。
            competitor_index = 2 if kind == "down" else 3
            events = list(self.events)
            old = events[competitor_index]
            events[competitor_index] = Touch(old.time, old.order, old.contact, kind, old.x, old.y)
            self.guard.events = events
            self.guard.receipt({"index": competitor_index, "time": 1002.1}, 1000.19, 1000.192, True)
            reason = self.guard.observe({"reason": "confirmed", "judgement": "great", "direction": "fast",
                "combo_signature": kind}, 1000.18, 1000.20)
            self.assertEqual(reason, "competing_actual_commit")
        self.setUp()
        self.guard.receipt({"index": 0, "time": 1000.1}, 1000.1, 1000.102, True)
        self.guard.receipt({"index": 1, "time": 1000.124}, 1000.124, 1000.126, True)
        self.assertEqual(self.guard.observe({"reason": "confirmed", "judgement": "great", "direction": "fast",
            "combo_signature": "own-up"}, 1000.18, 1000.20), "vote")

    def test_probe_uncertainty_expands_render_safety_margin(self):
        self.guard.receipt({"index": 0, "time": 1000.1}, 1000.1, 1000.102, True, .030)
        evidence = {"reason": "confirmed", "judgement": "great", "direction": "fast", "combo_signature": "a"}
        self.assertEqual(self.guard.observe(evidence, 1000.14, 1000.15), "ambiguous_or_untrusted_commit")
        evidence["combo_signature"] = "b"
        self.assertEqual(self.guard.observe(evidence, 1000.18, 1000.20), "vote")

    def test_pending_proposal_cancelled_by_attributed_perfect_or_reverse(self):
        for changes, reason in (({"judgement": "perfect", "reason": "perfect_confirmed"}, "perfect"),
                                ({"direction": "late"}, "reverse_direction")):
            self.setUp()
            for number in range(3): self.vote(number)
            self.assertIsNotNone(self.guard.pending)
            self.assertEqual(self.vote(3, **changes), reason)
            self.assertIsNone(self.guard.pending)

    def test_unattributed_reverse_and_blank_do_not_erase_trend_or_proposal(self):
        self.vote(0)
        self.assertEqual(self.guard.observe({"reason": "great_unconfirmed"}, 1001, 1001.1), "unknown_no_vote")
        self.assertEqual(len(self.guard.votes), 1)
        self.vote(1)
        self.vote(2)
        proposal = self.guard.pending
        self.assertEqual(self.guard.observe({"reason": "confirmed", "judgement": "great", "direction": "late",
            "combo_signature": "unattributed"}, 1005, 1005.1), "ambiguous_or_untrusted_commit")
        self.assertIs(self.guard.pending, proposal)
        self.guard.observe({"reason": "hud_unknown"}, 1005.2, 1005.3)
        self.assertIsNone(self.guard.pending)

    def test_before_effective_boundary_receipt_cannot_vote(self):
        for number in range(3): self.vote(number)
        self.guard.applied(45, 1004.3)
        self.guard.published({"events": [{"index": 6, "time": 1006.145, "game_phase_correction_ms": 45}]})
        self.guard.receipt({"index": 6, "time": 1006.145}, 1006.145, 1006.147, True)
        self.guard.receipts.clear()
        self.guard.receipt({"index": 4, "time": 1006.2}, 1006.2, 1006.202, True)
        self.assertEqual(self.guard.observe({"reason": "confirmed", "judgement": "great", "direction": "fast",
            "combo_signature": "old"}, 1006.28, 1006.3), "before_effective_boundary")
        self.assertFalse(self.guard.votes)


@unittest.skipUnless(native_engine.available(), "先构建 Native")
class TapFeedbackNativeTests(unittest.TestCase):
    def timeline(self, events):
        timeline = native_engine.module().Timeline([asdict(value) for value in events])
        timeline.start(10, 10, 0)
        return timeline

    def test_safe_boundary_each_direction_and_old_api_is_absent(self):
        events = compile_touches(chart_at(.1, 1.1, 2.1))
        for phase in (-45, 45):
            timeline = self.timeline(events)
            first = timeline.next(10)
            self.assertFalse(timeline.try_set_tap_feedback_phase(phase, 10.2, 0))
            self.assertFalse(timeline.try_set_tap_feedback_phase(phase, 10.2, 3))
            self.assertFalse(timeline.try_set_tap_feedback_phase(phase, 10.48, 2))
            self.assertTrue(timeline.try_set_tap_feedback_phase(phase, 10.2, 2))
            second = timeline.next(10.31)
            third = timeline.next(second["end"] - .19)
            actions = second["events"] + third["events"]
            self.assertAlmostEqual(actions[0]["time"], 11.1 + phase / 1000)
            self.assertAlmostEqual(first["events"][0]["time"], 10.1)
            self.assertFalse(hasattr(timeline, "set_future_phase_correction"))

    def test_hold_and_future_boundary_cannot_be_shifted(self):
        hold = (Touch(.1, 2, 0, "down", 500), Touch(2, 0, 0, "up", 500))
        timeline = self.timeline(hold)
        timeline.next(10)
        self.assertFalse(timeline.try_set_tap_feedback_phase(45, 10.2, 1))
        timeline = self.timeline(compile_touches(chart_at(.1, .55, 2)))
        timeline.next(10)
        self.assertFalse(timeline.try_set_tap_feedback_phase(-45, 10.2, 2))

    def run_player(self, initial=None, direction="fast"):
        chart = chart_at(.1, 2.1, 4.1, 6.1, 8.1, 10.1, 12.1, 14.1)
        events = compile_touches(chart)
        clock = Clock()
        device = ScriptDevice(clock)
        with tempfile.TemporaryDirectory() as directory:
            player = NativePlayer(None, events, Path(directory), lambda: False, device=device,
                clock=clock, sleeper=clock.sleep, tap_feedback_initial_step_ms=initial,
                tap_feedback_chart=chart)
            player.prepare()
            original_sleep = player.sleeper
            observed = set()
            def observe(seconds):
                original_sleep(seconds)
                for number, gesture in enumerate(chart.gestures):
                    phase = 0 if player.tap_feedback is None else player.tap_feedback.phase_ms / 1000
                    target = 1000 + gesture.start + phase
                    if number not in observed and clock() >= target + .08:
                        observed.add(number)
                        player.observe_tap_feedback({"reason": "confirmed", "judgement": "great",
                            "direction": direction, "combo_signature": str(number)}, clock(), clock())
            player.sleeper = observe
            report = player.play(1000, 0)
            player.close()
            metadata = report.get("native_touch_receipts", {})
            if metadata.get("status") == "written":
                rows = [json.loads(line) for line in Path(metadata["path"]).read_text().splitlines()]
                self.assertEqual([row["index"] for row in rows], list(range(len(events))))
                self.assertEqual(len(rows), report["executed_actions"])
                for row in rows:
                    planned = events[row["index"]].time
                    self.assertAlmostEqual(row["planned_target_relative_s"], planned)
                    self.assertAlmostEqual((row["effective_target_relative_s"] - planned) * 1000,
                                           row["game_phase_correction_ms"])
                    self.assertAlmostEqual((row["actual_barrier_relative_s"] - row["effective_target_relative_s"]) * 1000,
                                           row["execution_drift_ms"])
        return device.commands, report

    def test_fake_device_execution_each_direction_no_underflow_frozen_epoch(self):
        for direction, sign in (("fast", 1), ("late", -1)):
            _, report = self.run_player(45, direction)
            feedback = report["tap_feedback"]
            self.assertEqual(feedback["correction_ms"], sign * 60)
            self.assertEqual([row["new_ms"] for row in feedback["applications"]], [sign * 45, sign * 60])
            self.assertTrue(all(row["status"] == "executed" for row in feedback["applications"]))
            self.assertEqual(report["queue_underflows"], 0)
            self.assertEqual(report["sent_actions"], report["executed_actions"])
            self.assertEqual(report["playback_epoch_s"], 1000)
            self.assertEqual(report["frozen_timing_offset_ms"], 0)
            self.assertTrue(report["release_confirmed"])

    def test_disabled_path_unchanged_and_missing_api_degrades(self):
        commands, report = self.run_player()
        self.assertNotIn("tap_feedback", report)
        self.assertFalse(report["game_phase_feedback_enabled"])
        module = native_engine.module()
        original = module.Timeline
        class OldTimeline:
            def __init__(self, source): self.inner = original(source)
            def __getattr__(self, name):
                if name == "try_set_tap_feedback_phase": raise AttributeError(name)
                return getattr(self.inner, name)
        with patch.object(module, "Timeline", OldTimeline):
            unavailable_commands, unavailable_report = self.run_player(45)
        self.assertEqual(commands, unavailable_commands)
        self.assertEqual(unavailable_report["tap_feedback"]["status"], "unavailable")
        self.assertNotIn("native_touch_receipts", unavailable_report)
        self.assertFalse(unavailable_report["game_phase_feedback_enabled"])
        self.assertIsNone(unavailable_report["game_phase_feedback_source"])

    def test_logging_disabled_keeps_feedback_and_receipts_in_memory(self):
        with patch("project_sekai.diagnostics.enabled", return_value=False):
            _, report = self.run_player(45)
        self.assertEqual(report["tap_feedback"]["correction_ms"], 60, report["tap_feedback"])
        self.assertEqual(report["native_touch_receipts"]["status"], "disabled")
        self.assertEqual(report["native_touch_receipts"]["captured_actions"], report["executed_actions"])
        self.assertTrue(report["release_confirmed"])
        self.assertEqual(report["game_phase_feedback_source"], "tap_feedback")
        self.assertTrue(report["game_phase_feedback_enabled"])
        self.assertNotIn("legacy_game_phase_feedback_enabled", report)

    def test_normal_two_second_idle_observer_capture_reaches_actual_execution(self):
        chart = chart_at(.1, 1.9, 3.9, 5.9, 8.2, 10.2, 12.2, 14.2, 16.2)
        events = compile_touches(chart)
        clock = Clock()
        device = ScriptDevice(clock)
        captures = []
        with tempfile.TemporaryDirectory() as directory:
            def idle_observer():
                requested_at = clock()
                captures.append(requested_at)
                phase = player.tap_feedback.phase_ms / 1000
                candidates = [index for index, gesture in enumerate(chart.gestures)
                              if 0 <= requested_at - (1000 + gesture.start + phase) <= .280]
                clock.sleep(.020)
                evidence = ({"reason": "confirmed", "judgement": "great", "direction": "fast",
                    "combo_signature": str(candidates[-1])} if candidates else {"reason": "great_unconfirmed"})
                player.observe_tap_feedback(evidence, requested_at, clock())
            player = NativePlayer(None, events, Path(directory), lambda: False, device=device,
                clock=clock, sleeper=clock.sleep, observation_interval=2., idle_observer=idle_observer,
                tap_feedback_initial_step_ms=45, tap_feedback_chart=chart)
            player.prepare()
            report = player.play(1000, 0)
            player.close()
        self.assertTrue(all(right - left >= 2. - 1e-6 for left, right in zip(captures, captures[1:])))
        self.assertGreaterEqual(report["observation"]["minimum_headroom_ms"], 420)
        self.assertEqual(report["tap_feedback"]["correction_ms"], 60, report["tap_feedback"])
        self.assertEqual([row["status"] for row in report["tap_feedback"]["applications"]], ["executed", "executed"])
        self.assertEqual(report["queue_underflows"], 0)
        self.assertTrue(report["release_confirmed"])
