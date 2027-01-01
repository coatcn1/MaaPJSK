import csv
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from project_sekai.challenge_live import ChallengeLive
from project_sekai.ocr import Reading
from project_sekai.solo_live import SoloLive
from project_sekai.song_identity import Identity, SongMatcher


def song(phase, number=115):
    return Identity(number, "测试曲", "master", 30, .99, .95, "测试曲", .99, 1., phase)


class PreparationIdentityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.frame = np.full((720, 1280, 3), 150, np.uint8)
        self.chart = SimpleNamespace(first=SimpleNamespace(start=1.), gestures=[], duration=3.)
        self.events = [SimpleNamespace(time=.98)]
        self.enterContext(patch("project_sekai.solo_live.parse_sus", return_value=self.chart))
        self.enterContext(patch("project_sekai.solo_live.compile_touches", return_value=self.events))
        anchor = self.enterContext(patch("project_sekai.solo_live.StartAnchor")).return_value
        anchor.observe.return_value, anchor.samples, anchor.fit = 123., [], {}
        self.margin = self.enterContext(patch("project_sekai.solo_live.confirm_native_startup_margin"))
        self.native = self.enterContext(patch("project_sekai.native_player.NativePlayer"))
        self.native.return_value.report = {}

    def workflow(self, kind, *, selected=None, prepared=None, ready=None, final=None):
        live = kind.__new__(kind)
        live.report_root, live.log, live.pause = self.root, Mock(), Mock()
        live.stop_requested = lambda: False
        live.native_startup_guard = True
        live.device, live.navigator, live.ocr = Mock(), Mock(threshold=.83), Mock()
        live.navigator.match.side_effect = lambda frame, name, *area: (float(name == "playing"), (0, 0))
        live.ocr.read.side_effect = lambda frame, box: Reading("軽量" if box[0] == 43 else "HARD", .99)
        live.enter_challenge, live._auto_state = Mock(return_value=True), Mock(return_value=False)
        live.open_song_select = live.wait_preparation = live.screenshot = Mock(return_value=self.frame)
        live.prepare_round = Mock()
        live.observe_preplay_life, live.save_evidence, live.abort_failed_startup = Mock(), Mock(), Mock()
        live.play, live.play_native, live.set_performance_trace_plan = Mock(), Mock(), Mock()
        live.collect = lambda report, directory: report.update(completed=True, judgements={
            "perfect": 1, "great": 0, "good": 0, "bad": 0, "miss": 0, "perfect_rate": 1., "total": 1})
        live.repository = Mock()
        live.repository.songs = {115: {"title": "测试曲", "charts": {"master": {
            "music_id": 115, "difficulty": "master", "sha256": "hash", "path": "a.sus", "total_note_count": 1}}}}
        live.matcher = SongMatcher.__new__(SongMatcher)
        live.matcher.repository, live.matcher.ids = live.repository, []
        live.matcher.ocr = Mock()
        live.matcher.ocr.read.return_value = Reading("MASTER", .99)
        match = live.matcher.match
        preparations = iter((prepared, ready))

        def recognize(frame, difficulty, phase):
            if phase == "final":
                return final or song("final")
            result = selected if phase == "song_select" else next(preparations)
            if isinstance(result, Exception):
                raise result
            # 未读到的阶段走实际双通道匹配器，不能由测试自行指定可恢复错误。
            return result or match(frame, difficulty, phase)

        live.matcher.match = Mock(side_effect=recognize)
        return live

    def test_challenge_keeps_first_match_when_ready_title_scrolls_out(self):
        live = self.workflow(ChallengeLive, prepared=song("prepare"))
        report, = live.run(1, "master", "random")
        self.assertEqual(report["preparation_identity"]["song_id"], 115)
        self.assertIn("未确认", report["identity_checks"]["ready"][-1]["error"])
        self.assertEqual(report["final_identity"]["song_id"], 115)
        self.assertEqual(live.navigator.tap.call_args_list[-1].args[:2], (1013, 563))
        live.play.assert_called_once()
        live.repository.load_chart.assert_called_once_with(115, "master")

    def test_unreadable_selection_and_preparation_bind_only_after_real_opening(self):
        for kind, mode, engine in [(SoloLive, "current", "legacy"), (SoloLive, "random", "native"),
                                   (ChallengeLive, "random", "native")]:
            with self.subTest(kind=kind, mode=mode, engine=engine):
                self.native.reset_mock()
                self.margin.reset_mock()
                live = self.workflow(kind)
                live.tap_feedback_options = Mock(return_value={"tap_feedback_initial_step_ms": 45,
                                                               "tap_feedback_chart": self.chart})
                def verify_order(*args):
                    self.assertEqual(live.matcher.match.call_args.args[-1], "final")
                    return "chart"
                live.repository.load_chart.side_effect = verify_order
                report, = live.run(1, "master", mode, -51, engine=engine, tap_feedback_initial_step_ms=45)
                self.assertNotIn("preparation_identity", report)
                self.assertEqual(report["final_identity"]["song_id"], 115)
                self.assertEqual(report["chart"]["music_id"], 115)
                live.repository.load_chart.assert_called_once_with(115, "master")
                live.set_performance_trace_plan.assert_called_once_with(self.events)
                self.assertEqual(sum(c.args[:2] == (1013, 563) for c in live.navigator.tap.call_args_list), 1)
                self.assertEqual(live.performed_rounds, 1)
                if engine == "native":
                    self.assertIsNone(self.native.call_args.args[1])
                    self.native.return_value.bind_plan.assert_called_once_with(
                        self.events, tap_feedback_initial_step_ms=45, tap_feedback_chart=self.chart)
                    self.native.return_value.close.assert_called_once()
                    self.margin.assert_called_once_with(123., .98, -51, report)
                    live.play_native.assert_called_once()
                else:
                    live.play.assert_called_once()
        with (self.root / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
            self.assertEqual([row["song_id"] for row in csv.DictReader(stream)], ["115"] * 3)

    def test_known_selection_or_ready_identity_still_blocks_a_different_opening(self):
        for kind, kwargs in [(SoloLive, {"selected": song("song_select")}),
                             (ChallengeLive, {"ready": song("prepare")})]:
            with self.subTest(kind=kind):
                live = self.workflow(kind, final=song("final", 288), **kwargs)
                with self.assertRaisesRegex(RuntimeError, "歌曲不同"):
                    live.run(1, "master", "current")
                live.play.assert_not_called()
                live.abort_failed_startup.assert_called_once()

    def test_conflict_before_start_and_invalid_chart_after_start_never_play(self):
        live = self.workflow(ChallengeLive, prepared=song("prepare"), ready=ValueError("封面与标题身份冲突"))
        with self.assertRaisesRegex(ValueError, "身份冲突"):
            live.run(1, "master", "random")
        self.assertNotIn((1013, 563), [c.args[:2] for c in live.navigator.tap.call_args_list])
        live.play.assert_not_called()
        live = self.workflow(SoloLive)
        live.repository.load_chart.side_effect = ValueError("本地谱面 SHA256 校验失败")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            live.run(1, "master", "random", engine="native")
        self.native.return_value.close.assert_called_once()
        self.native.return_value.bind_plan.assert_not_called()
        live.play_native.assert_not_called()
        live.abort_failed_startup.assert_called_once()

    def test_unresolved_opening_releases_empty_player_and_never_guesses_a_chart(self):
        live = self.workflow(ChallengeLive)
        before = live.matcher.match.side_effect
        def recognize(frame, difficulty, phase):
            if phase == "final":
                raise ValueError("开场未确认")
            return before(frame, difficulty, phase)
        live.matcher.match.side_effect = recognize
        with self.assertRaisesRegex(RuntimeError, "两个识别阶段"):
            live.run(1, "master", "random", engine="native")
        self.native.return_value.close.assert_called_once()
        live.repository.load_chart.assert_not_called()
        live.play_native.assert_not_called()
        self.assertEqual(live.performed_rounds, 0)

    def test_specified_search_rechecks_unclear_frames_without_resubmitting_or_changing_target(self):
        live = self.workflow(SoloLive)
        live.last_report = {}
        live.select_all_search_category, live.submit_song_search = Mock(), Mock()
        live.checked_search_page = Mock(return_value=self.frame)
        live.search_clear_visible = Mock(return_value=True)
        live.search_query_readings = Mock(return_value=[])
        live.specified_decide_state = Mock(return_value="ready")
        selected = song("song_select")
        before = live.matcher.match.side_effect
        readings = iter((None, selected, selected, None, None))
        live.matcher.match.side_effect = lambda *args: next(readings) or before(*args)
        self.assertEqual(live.select("master", "specified", song_name="测试曲")[0], selected)
        live.submit_song_search.assert_called_once()
        self.assertEqual(live.last_report["search_result_query_verification"]["target_confirmation_frames"], 2)
